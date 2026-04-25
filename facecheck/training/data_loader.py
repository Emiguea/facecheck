import os
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from .config import TRAINING_CONFIG, FER2013_CONFIG


class FER2013DataLoader:
    def __init__(self, data_path=None, config=None):
        self.data_path = data_path
        self.config = config or TRAINING_CONFIG
        self.fer_config = FER2013_CONFIG
        
        self.x_train = None
        self.y_train = None
        self.x_val = None
        self.y_val = None
        self.x_test = None
        self.y_test = None
        self.class_weights = None
    
    def load_from_csv(self, csv_path, usage_col='Usage'):
        print(f"Loading data from CSV: {csv_path}")
        
        df = pd.read_csv(csv_path)
        
        if 'pixels' not in df.columns:
            raise ValueError("CSV must contain 'pixels' column")
        
        if 'emotion' not in df.columns:
            raise ValueError("CSV must contain 'emotion' column")
        
        x = []
        y = []
        
        for idx, row in df.iterrows():
            pixels = np.array(row['pixels'].split(), dtype=np.float32)
            img = pixels.reshape(48, 48)
            
            if self.config['grayscale']:
                img = np.expand_dims(img, axis=-1)
            else:
                img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2RGB)
            
            x.append(img)
            y.append(int(row['emotion']))
        
        x = np.array(x)
        y = np.array(y)
        
        if usage_col in df.columns:
            train_mask = df[usage_col].str.lower() == 'training'
            val_mask = df[usage_col].str.lower() == 'publictest'
            test_mask = df[usage_col].str.lower() == 'privatetest'
            
            self.x_train = x[train_mask]
            self.y_train = y[train_mask]
            self.x_val = x[val_mask]
            self.y_val = y[val_mask]
            self.x_test = x[test_mask]
            self.y_test = y[test_mask]
        else:
            self._split_data(x, y)
        
        self._calculate_class_weights()
        self._normalize_data()
        
        self._print_data_info()
        return self
    
    def load_from_directory(self, directory, image_extensions=['.jpg', '.jpeg', '.png', '.bmp']):
        print(f"Loading data from directory: {directory}")
        
        emotion_dirs = [d for d in os.listdir(directory) 
                       if os.path.isdir(os.path.join(directory, d))]
        
        emotion_dirs = sorted(emotion_dirs)
        
        x = []
        y = []
        label_map = {}
        
        for label_idx, emotion_dir in enumerate(emotion_dirs):
            emotion_path = os.path.join(directory, emotion_dir)
            label_map[label_idx] = emotion_dir
            
            for img_name in os.listdir(emotion_path):
                if any(img_name.lower().endswith(ext) for ext in image_extensions):
                    img_path = os.path.join(emotion_path, img_name)
                    img = cv2.imread(img_path)
                    
                    if img is None:
                        continue
                    
                    if self.config['grayscale']:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        img = np.expand_dims(img, axis=-1)
                    else:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    img = cv2.resize(img, self.config['image_size'])
                    
                    x.append(img)
                    y.append(label_idx)
        
        x = np.array(x)
        y = np.array(y)
        
        self._split_data(x, y)
        self._calculate_class_weights()
        self._normalize_data()
        
        print(f"Label mapping: {label_map}")
        self._print_data_info()
        return self
    
    def _split_data(self, x, y, test_size=0.2, val_size=0.2):
        x_train, x_temp, y_train, y_temp = train_test_split(
            x, y, test_size=test_size + val_size, stratify=y, random_state=42
        )
        
        val_ratio = val_size / (test_size + val_size)
        x_val, x_test, y_val, y_test = train_test_split(
            x_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
        )
        
        self.x_train = x_train
        self.y_train = y_train
        self.x_val = x_val
        self.y_val = y_val
        self.x_test = x_test
        self.y_test = y_test
    
    def _calculate_class_weights(self):
        classes = np.unique(self.y_train)
        self.class_weights = class_weight.compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=self.y_train
        )
        self.class_weights = {i: weight for i, weight in enumerate(self.class_weights)}
    
    def _normalize_data(self):
        self.x_train = self.x_train.astype('float32') / 255.0
        self.x_val = self.x_val.astype('float32') / 255.0
        if self.x_test is not None and len(self.x_test) > 0:
            self.x_test = self.x_test.astype('float32') / 255.0
    
    def _print_data_info(self):
        print("\nDataset Information:")
        print(f"  Training samples: {len(self.x_train)}")
        print(f"  Validation samples: {len(self.x_val)}")
        print(f"  Test samples: {len(self.x_test) if self.x_test is not None else 0}")
        print(f"  Image shape: {self.x_train[0].shape}")
        print(f"  Class weights: {self.class_weights}")
        
        print("\nClass distribution (Training):")
        train_counts = np.bincount(self.y_train)
        for i, count in enumerate(train_counts):
            emotion = self.fer_config['emotion_labels'][i]
            print(f"  {emotion}: {count}")
    
    def get_data(self):
        return {
            'x_train': self.x_train,
            'y_train': self.y_train,
            'x_val': self.x_val,
            'y_val': self.y_val,
            'x_test': self.x_test,
            'y_test': self.y_test,
            'class_weights': self.class_weights
        }


def create_data_generators(x_train, y_train, x_val, y_val, 
                            batch_size=None, augment_config=None):
    if batch_size is None:
        batch_size = TRAINING_CONFIG['batch_size']
    
    if augment_config is None:
        augment_config = TRAINING_CONFIG['data_augmentation']
    
    y_train = tf.keras.utils.to_categorical(y_train)
    y_val = tf.keras.utils.to_categorical(y_val)
    
    train_datagen = ImageDataGenerator(**augment_config)
    
    val_datagen = ImageDataGenerator()
    
    train_generator = train_datagen.flow(
        x_train, y_train,
        batch_size=batch_size,
        shuffle=True,
        seed=42
    )
    
    val_generator = val_datagen.flow(
        x_val, y_val,
        batch_size=batch_size,
        shuffle=False
    )
    
    return train_generator, val_generator


def load_fer2013(csv_path=None, data_dir=None):
    loader = FER2013DataLoader()
    
    if csv_path and os.path.exists(csv_path):
        return loader.load_from_csv(csv_path)
    elif data_dir and os.path.exists(data_dir):
        return loader.load_from_directory(data_dir)
    else:
        raise ValueError("Must provide either csv_path or data_dir")


def create_tf_datasets(x_train, y_train, x_val, y_val, 
                        batch_size=None, augment_config=None,
                        num_classes=None):
    if batch_size is None:
        batch_size = TRAINING_CONFIG['batch_size']
    
    if augment_config is None:
        augment_config = TRAINING_CONFIG['data_augmentation']
    
    if num_classes is None:
        num_classes = TRAINING_CONFIG['num_classes']
    
    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
    y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes)
    
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train_cat))
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val_cat))
    
    def augment_image(image, label):
        image = tf.image.resize_with_crop_or_pad(
            image, 
            image.shape[0] + 4, 
            image.shape[1] + 4
        )
        image = tf.image.random_crop(image, size=image.shape)
        
        if augment_config.get('horizontal_flip', False):
            image = tf.image.random_flip_left_right(image)
        
        rotation_range = augment_config.get('rotation_range', 0)
        if rotation_range > 0:
            k = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32)
            image = tf.image.rot90(image, k=k)
        
        return image, label
    
    train_ds = train_ds.map(
        augment_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    return train_ds, val_ds


def create_weighted_tf_dataset(x, y, hard_indices, 
                                 hard_weight=2.0,
                                 batch_size=32,
                                 augment=True,
                                 augment_config=None,
                                 num_classes=None):
    if augment_config is None:
        augment_config = TRAINING_CONFIG['data_augmentation']
    
    if num_classes is None:
        num_classes = TRAINING_CONFIG['num_classes']
    
    y_cat = tf.keras.utils.to_categorical(y, num_classes)
    
    all_indices = np.arange(len(x))
    hard_indices_set = set(hard_indices)
    normal_indices = [i for i in all_indices if i not in hard_indices_set]
    
    normal_indices = np.array(normal_indices, dtype=np.int64)
    hard_indices_arr = np.array(list(hard_indices_set), dtype=np.int64)
    
    print(f"  Normal samples: {len(normal_indices)}, Hard samples: {len(hard_indices_arr)}")
    print(f"  Hard sample weight: {hard_weight}x")
    
    if len(hard_indices_arr) == 0:
        ds = tf.data.Dataset.from_tensor_slices((x, y_cat))
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), len(x) // batch_size + 1
    
    x_normal = x[normal_indices]
    y_normal = y_cat[normal_indices]
    
    x_hard = x[hard_indices_arr]
    y_hard = y_cat[hard_indices_arr]
    
    normal_ds = tf.data.Dataset.from_tensor_slices((x_normal, y_normal))
    hard_ds = tf.data.Dataset.from_tensor_slices((x_hard, y_hard))
    
    def augment_image(image, label):
        image = tf.image.resize_with_crop_or_pad(
            image, 
            image.shape[0] + 4, 
            image.shape[1] + 4
        )
        image = tf.image.random_crop(image, size=image.shape)
        
        if augment_config.get('horizontal_flip', False):
            image = tf.image.random_flip_left_right(image)
        
        return image, label
    
    if augment:
        normal_ds = normal_ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
        hard_ds = hard_ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    total_normal = len(normal_indices)
    total_hard = len(hard_indices_arr)
    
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
    
    weighted_ds = weighted_ds.shuffle(1000)
    weighted_ds = weighted_ds.batch(batch_size)
    weighted_ds = weighted_ds.prefetch(tf.data.AUTOTUNE)
    
    steps_per_epoch = (total_normal + total_hard + batch_size - 1) // batch_size
    
    return weighted_ds, steps_per_epoch
