import os
import numpy as np
from datetime import datetime
import tensorflow as tf
from tensorflow.keras import optimizers, callbacks
from .models import get_model
from .data_loader import FER2013DataLoader, create_data_generators, create_tf_datasets
from .hard_example_mining import HardExampleMiner, analyze_boundary_cases
from .config import TRAINING_CONFIG, FER2013_CONFIG


class CustomCSVLogger(callbacks.Callback):
    def __init__(self, filename, separator=',', append=False):
        super().__init__()
        self.filename = filename
        self.separator = separator
        self.append = append
        self.file = None
        self.writer = None
        self.keys = None
    
    def on_train_begin(self, logs=None):
        if self.append:
            mode = 'a'
        else:
            mode = 'w'
        
        self.file = open(self.filename, mode)
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        
        if self.keys is None:
            self.keys = sorted(logs.keys())
            if self.file.tell() == 0:
                header = self.separator.join(['epoch'] + self.keys) + '\n'
                self.file.write(header)
        
        row = [str(epoch)]
        for key in self.keys:
            row.append(str(logs.get(key, '')))
        
        self.file.write(self.separator.join(row) + '\n')
        self.file.flush()
    
    def on_train_end(self, logs=None):
        if self.file:
            self.file.close()


class TrainingState:
    def __init__(self):
        self.initial_epoch = 0
        self.total_epochs = 0
        self.best_val_accuracy = 0.0
        self.best_weights = None
        self.patience_counter = 0
        self.current_learning_rate = None


def create_weighted_dataset(base_dataset, hard_indices, total_samples, 
                              hard_weight=2.0, batch_size=32, 
                              shuffle_buffer=1000, prefetch=True):
    is_hard = np.zeros(total_samples, dtype=bool)
    is_hard[hard_indices] = True
    
    normal_indices = np.where(~is_hard)[0]
    hard_idx_array = np.where(is_hard)[0]
    
    print(f"  Normal samples: {len(normal_indices)}, Hard samples: {len(hard_idx_array)}")
    print(f"  Hard sample weight: {hard_weight}x")
    
    normal_ds = base_dataset.enumerate().filter(
        lambda idx, _: tf.reduce_any(idx == normal_indices)
    ).map(lambda _, data: data)
    
    hard_ds = base_dataset.enumerate().filter(
        lambda idx, _: tf.reduce_any(idx == hard_idx_array)
    ).map(lambda _, data: data)
    
    total_normal = len(normal_indices)
    total_hard = len(hard_idx_array)
    
    if total_hard == 0:
        return base_dataset.shuffle(shuffle_buffer).batch(batch_size).prefetch(tf.data.AUTOTUNE if prefetch else 1)
    
    normal_weight = 1.0
    hard_weight_val = hard_weight
    
    total_weight = (total_normal * normal_weight) + (total_hard * hard_weight_val)
    normal_prob = (total_normal * normal_weight) / total_weight
    hard_prob = (total_hard * hard_weight_val) / total_weight
    
    print(f"  Sampling probabilities - Normal: {normal_prob:.2%}, Hard: {hard_prob:.2%}")
    
    normal_ds_repeat = normal_ds.repeat()
    hard_ds_repeat = hard_ds.repeat()
    
    weighted_ds = tf.data.Dataset.sample_from_datasets(
        [normal_ds_repeat, hard_ds_repeat],
        weights=[normal_prob, hard_prob],
        seed=42
    )
    
    weighted_ds = weighted_ds.shuffle(shuffle_buffer)
    weighted_ds = weighted_ds.batch(batch_size)
    
    if prefetch:
        weighted_ds = weighted_ds.prefetch(tf.data.AUTOTUNE)
    
    steps_per_epoch = (total_normal + total_hard + batch_size - 1) // batch_size
    
    return weighted_ds, steps_per_epoch


def train_model(data_path=None, 
                data_type='csv',
                model_name='resnet18',
                epochs=None,
                batch_size=None,
                learning_rate=None,
                output_dir='./training_output',
                use_class_weights=True,
                perform_hard_mining=True,
                hard_mining_iterations=1,
                hard_example_weight=2.0,
                use_tf_dataset=True,
                **kwargs):
    os.makedirs(output_dir, exist_ok=True)
    
    if epochs is None:
        epochs = TRAINING_CONFIG['epochs']
    if batch_size is None:
        batch_size = TRAINING_CONFIG['batch_size']
    if learning_rate is None:
        learning_rate = TRAINING_CONFIG['learning_rate']
    
    state = TrainingState()
    state.total_epochs = epochs * (hard_mining_iterations if perform_hard_mining else 1)
    
    print("="*70)
    print("FaceCheck - Emotion Recognition Training (Improved)")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Model: {model_name}")
    print(f"  Base Epochs per iteration: {epochs}")
    print(f"  Total effective epochs: {state.total_epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Learning Rate: {learning_rate}")
    print(f"  Output Directory: {output_dir}")
    print(f"  Class Weights: {'Yes' if use_class_weights else 'No'}")
    print(f"  Hard Example Mining: {'Yes' if perform_hard_mining else 'No'}")
    print(f"  TF Dataset Dynamic Sampling: {'Yes' if use_tf_dataset else 'No'}")
    if perform_hard_mining:
        print(f"  Hard Mining Iterations: {hard_mining_iterations}")
        print(f"  Hard Sample Weight: {hard_example_weight}x")
    
    print("\nLoading data...")
    if data_type == 'csv':
        loader = FER2013DataLoader()
        loader.load_from_csv(data_path)
    else:
        loader = FER2013DataLoader()
        loader.load_from_directory(data_path)
    
    data = loader.get_data()
    x_train, y_train = data['x_train'], data['y_train']
    x_val, y_val = data['x_val'], data['y_val']
    x_test, y_test = data['x_test'], data['y_test']
    class_weights = data['class_weights'] if use_class_weights else None
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_save_path = os.path.join(output_dir, f'emotion_model_{model_name}_{timestamp}.h5')
    best_model_path = os.path.join(output_dir, f'best_model_{model_name}_{timestamp}.h5')
    
    print(f"\nBuilding {model_name} model...")
    model = get_model(model_name, **kwargs)
    model.summary()
    
    optimizer = optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    hard_indices = []
    
    y_val_cat = tf.keras.utils.to_categorical(y_val)
    val_steps = (len(x_val) + batch_size - 1) // batch_size
    
    if x_test is not None and len(x_test) > 0:
        y_test_cat = tf.keras.utils.to_categorical(y_test)
    
    for iteration in range(hard_mining_iterations if perform_hard_mining else 1):
        print(f"\n{'='*70}")
        print(f"Training Iteration {iteration + 1}/{hard_mining_iterations if perform_hard_mining else 1}")
        print(f"Current epoch offset: {state.initial_epoch}")
        print("="*70)
        
        if use_tf_dataset:
            print("\nCreating tf.data.Dataset with dynamic sampling...")
            train_ds, val_ds = create_tf_datasets(
                x_train, y_train, x_val, y_val,
                batch_size=batch_size,
                augment_config=TRAINING_CONFIG['data_augmentation']
            )
            
            if perform_hard_mining and iteration > 0 and len(hard_indices) > 0:
                print(f"\nApplying weighted sampling for hard examples...")
                base_train_ds = train_ds.unbatch()
                train_ds, steps_per_epoch = create_weighted_dataset(
                    base_train_ds,
                    hard_indices,
                    total_samples=len(x_train),
                    hard_weight=hard_example_weight,
                    batch_size=batch_size
                )
            else:
                steps_per_epoch = (len(x_train) + batch_size - 1) // batch_size
            
            val_ds = val_ds.batch(batch_size)
        else:
            print("\nCreating ImageDataGenerator...")
            train_gen, val_gen = create_data_generators(
                x_train, y_train, x_val, y_val,
                batch_size=batch_size
            )
            train_ds = train_gen
            val_ds = val_gen
            steps_per_epoch = len(train_gen)
        
        iteration_epochs = state.initial_epoch + epochs
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=TRAINING_CONFIG['reduce_lr_factor'],
            patience=TRAINING_CONFIG['reduce_lr_patience'],
            min_lr=1e-7,
            verbose=1
        )
        
        model_checkpoint = callbacks.ModelCheckpoint(
            best_model_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
        
        csv_logger = CustomCSVLogger(
            os.path.join(output_dir, f'training_log_{timestamp}.csv'),
            append=state.initial_epoch > 0
        )
        
        iteration_callbacks = [reduce_lr, model_checkpoint, csv_logger]
        
        print(f"\nStarting training from epoch {state.initial_epoch + 1} to {iteration_epochs}...")
        print(f"Steps per epoch: {steps_per_epoch}")
        
        history = model.fit(
            train_ds,
            epochs=iteration_epochs,
            initial_epoch=state.initial_epoch,
            steps_per_epoch=steps_per_epoch if use_tf_dataset else None,
            validation_data=val_ds,
            validation_steps=val_steps if use_tf_dataset else None,
            class_weight=class_weights,
            callbacks=iteration_callbacks,
            verbose=1
        )
        
        state.initial_epoch = iteration_epochs
        
        print("\nEvaluating model on validation set...")
        if use_tf_dataset:
            val_loss, val_acc = model.evaluate(val_ds, verbose=1, steps=val_steps)
        else:
            val_loss, val_acc = model.evaluate(val_ds, verbose=1)
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        
        if x_test is not None and len(x_test) > 0:
            print("\nEvaluating model on test set...")
            test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=1)
            print(f"Test Loss: {test_loss:.4f}")
            print(f"Test Accuracy: {test_acc:.4f}")
        
        if perform_hard_mining and iteration < hard_mining_iterations - 1:
            print(f"\n{'='*70}")
            print("Performing Hard Example Mining on Training Data...")
            print("="*70)
            
            miner = HardExampleMiner(model=model)
            mining_output = os.path.join(output_dir, f'hard_mining_iter_{iteration+1}')
            
            print("\nAnalyzing training data for hard examples...")
            results = miner.analyze_dataset(
                x_train, y_train,
                save_examples=True,
                output_dir=mining_output
            )
            
            miner.print_summary()
            
            hard_indices = [ex['index'] for ex in miner.hard_examples]
            print(f"\nFound {len(hard_indices)} hard examples in training data")
            print(f"These will be weighted {hard_example_weight}x in next iteration")
            
            print("\nAnalyzing boundary cases (Neutral vs Sad)...")
            boundary_cases = analyze_boundary_cases(
                model, x_train, y_train,
                emotion_pairs=[('Neutral', 'Sad')],
                confidence_threshold=TRAINING_CONFIG['hard_example_mining']['boundary_confidence_diff'],
                output_dir=mining_output
            )
            
            boundary_indices = [ex['index'] for ex in boundary_cases]
            for idx in boundary_indices:
                if idx not in hard_indices:
                    hard_indices.append(idx)
            
            print(f"Total weighted samples (hard + boundary): {len(hard_indices)}")
    
    print(f"\n{'='*70}")
    print("Saving final model...")
    print("="*70)
    
    model.save(model_save_path)
    print(f"Model saved to: {model_save_path}")
    
    final_eval_path = os.path.join(output_dir, f'final_evaluation_{timestamp}.txt')
    with open(final_eval_path, 'w') as f:
        f.write("FaceCheck Training Evaluation (Improved Version)\n")
        f.write("="*50 + "\n\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Total Epochs Trained: {state.initial_epoch}\n")
        f.write(f"Hard Mining Iterations: {hard_mining_iterations if perform_hard_mining else 0}\n")
        f.write(f"Dynamic Sampling: {'Yes' if use_tf_dataset else 'No'}\n\n")
        f.write(f"Final Validation Accuracy: {val_acc:.4f}\n")
        f.write(f"Final Validation Loss: {val_loss:.4f}\n")
        if x_test is not None and len(x_test) > 0:
            f.write(f"Final Test Accuracy: {test_acc:.4f}\n")
            f.write(f"Final Test Loss: {test_loss:.4f}\n")
    
    print(f"\nTraining complete!")
    print(f"Model saved at: {model_save_path}")
    print(f"Best model saved at: {best_model_path}")
    print(f"Training logs saved at: {output_dir}")
    print(f"\nKey improvements in this version:")
    print(f"  - Single model instance across all iterations")
    print(f"  - tf.data.Dataset dynamic sampling (no data duplication)")
    print(f"  - initial_epoch for continuous training")
    print(f"  - Hard examples identified from training data, weighted dynamically")
    
    return {
        'model': model,
        'history': history.history,
        'model_path': model_save_path,
        'best_model_path': best_model_path,
        'val_accuracy': val_acc,
        'val_loss': val_loss,
        'total_epochs_trained': state.initial_epoch
    }


def evaluate_model(model_path, x_test, y_test, output_dir=None):
    print("="*70)
    print("Model Evaluation")
    print("="*70)
    
    model = tf.keras.models.load_model(model_path)
    print(f"Model loaded from: {model_path}")
    
    y_test_cat = tf.keras.utils.to_categorical(y_test)
    
    print("\nRunning evaluation...")
    loss, accuracy = model.evaluate(x_test, y_test_cat, verbose=1)
    
    print(f"\nTest Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    
    print("\nGenerating detailed analysis...")
    from sklearn.metrics import classification_report, confusion_matrix
    
    predictions = model.predict(x_test, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    
    emotion_labels = FER2013_CONFIG['emotion_labels']
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=emotion_labels))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        eval_path = os.path.join(output_dir, f'evaluation_{timestamp}.txt')
        with open(eval_path, 'w') as f:
            f.write("Model Evaluation Report\n")
            f.write("="*50 + "\n\n")
            f.write(f"Model: {model_path}\n")
            f.write(f"Test Loss: {loss:.4f}\n")
            f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
            f.write("Classification Report:\n")
            f.write(classification_report(y_test, y_pred, target_names=emotion_labels))
            f.write("\n\nConfusion Matrix:\n")
            f.write(str(cm))
        
        print(f"\nEvaluation report saved to: {eval_path}")
    
    return {
        'loss': loss,
        'accuracy': accuracy,
        'predictions': predictions,
        'y_pred': y_pred,
        'y_true': y_test
    }
