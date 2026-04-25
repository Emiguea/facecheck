import os
import numpy as np
from datetime import datetime
import tensorflow as tf
from tensorflow.keras import optimizers, callbacks
from .models import get_model
from .data_loader import FER2013DataLoader, create_data_generators
from .hard_example_mining import HardExampleMiner, analyze_boundary_cases
from .config import TRAINING_CONFIG, FER2013_CONFIG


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
                **kwargs):
    os.makedirs(output_dir, exist_ok=True)
    
    if epochs is None:
        epochs = TRAINING_CONFIG['epochs']
    if batch_size is None:
        batch_size = TRAINING_CONFIG['batch_size']
    if learning_rate is None:
        learning_rate = TRAINING_CONFIG['learning_rate']
    
    print("="*70)
    print("FaceCheck - Emotion Recognition Training")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Model: {model_name}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Learning Rate: {learning_rate}")
    print(f"  Output Directory: {output_dir}")
    print(f"  Class Weights: {'Yes' if use_class_weights else 'No'}")
    print(f"  Hard Example Mining: {'Yes' if perform_hard_mining else 'No'}")
    if perform_hard_mining:
        print(f"  Hard Mining Iterations: {hard_mining_iterations}")
    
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
    
    print("\nCreating data generators with augmentation...")
    train_gen, val_gen = create_data_generators(
        x_train, y_train, x_val, y_val,
        batch_size=batch_size
    )
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_save_path = os.path.join(output_dir, f'emotion_model_{model_name}_{timestamp}.h5')
    best_model_path = os.path.join(output_dir, f'best_model_{model_name}_{timestamp}.h5')
    
    for iteration in range(hard_mining_iterations if perform_hard_mining else 1):
        print(f"\n{'='*70}")
        print(f"Training Iteration {iteration + 1}/{hard_mining_iterations if perform_hard_mining else 1}")
        print("="*70)
        
        print(f"\nBuilding {model_name} model...")
        model = get_model(model_name, **kwargs)
        model.summary()
        
        optimizer = optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        training_callbacks = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=TRAINING_CONFIG['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=TRAINING_CONFIG['reduce_lr_factor'],
                patience=TRAINING_CONFIG['reduce_lr_patience'],
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                best_model_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            callbacks.CSVLogger(
                os.path.join(output_dir, f'training_log_{timestamp}.csv')
            )
        ]
        
        print("\nStarting training...")
        history = model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            class_weight=class_weights,
            callbacks=training_callbacks,
            verbose=1
        )
        
        print("\nEvaluating model on validation set...")
        val_loss, val_acc = model.evaluate(val_gen, verbose=1)
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        
        if x_test is not None and len(x_test) > 0:
            print("\nEvaluating model on test set...")
            y_test_cat = tf.keras.utils.to_categorical(y_test)
            test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=1)
            print(f"Test Loss: {test_loss:.4f}")
            print(f"Test Accuracy: {test_acc:.4f}")
        
        if perform_hard_mining and iteration < hard_mining_iterations - 1:
            print(f"\n{'='*70}")
            print("Performing Hard Example Mining...")
            print("="*70)
            
            miner = HardExampleMiner(model=model)
            mining_output = os.path.join(output_dir, f'hard_mining_iter_{iteration+1}')
            
            results = miner.analyze_dataset(
                x_val, y_val,
                save_examples=True,
                output_dir=mining_output
            )
            
            miner.print_summary()
            
            boundary_cases = analyze_boundary_cases(
                model, x_val, y_val,
                emotion_pairs=[('Neutral', 'Sad')],
                confidence_threshold=TRAINING_CONFIG['hard_example_mining']['boundary_confidence_diff'],
                output_dir=mining_output
            )
            
            print(f"\nAugmenting training data with hard examples...")
            x_train, y_train = miner.get_suggested_retraining_data(
                x_train, y_train,
                hard_example_weight=2.0
            )
            
            train_gen, val_gen = create_data_generators(
                x_train, y_train, x_val, y_val,
                batch_size=batch_size
            )
            
            print(f"New training samples: {len(x_train)}")
    
    print(f"\n{'='*70}")
    print("Saving final model...")
    print("="*70)
    
    model.save(model_save_path)
    print(f"Model saved to: {model_save_path}")
    
    final_eval_path = os.path.join(output_dir, f'final_evaluation_{timestamp}.txt')
    with open(final_eval_path, 'w') as f:
        f.write("FaceCheck Training Evaluation\n")
        f.write("="*50 + "\n\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Timestamp: {timestamp}\n\n")
        f.write(f"Validation Accuracy: {val_acc:.4f}\n")
        f.write(f"Validation Loss: {val_loss:.4f}\n")
        if x_test is not None and len(x_test) > 0:
            f.write(f"Test Accuracy: {test_acc:.4f}\n")
            f.write(f"Test Loss: {test_loss:.4f}\n")
    
    print(f"\nTraining complete!")
    print(f"Model saved at: {model_save_path}")
    print(f"Best model saved at: {best_model_path}")
    print(f"Training logs saved at: {output_dir}")
    
    return {
        'model': model,
        'history': history.history,
        'model_path': model_save_path,
        'best_model_path': best_model_path,
        'val_accuracy': val_acc,
        'val_loss': val_loss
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
