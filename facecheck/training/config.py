from ..config import EMOTION_LABELS, IMAGE_SIZE, GRAYSCALE

TRAINING_CONFIG = {
    'image_size': IMAGE_SIZE,
    'grayscale': GRAYSCALE,
    'num_classes': len(EMOTION_LABELS),
    'emotion_labels': EMOTION_LABELS,
    
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    'dropout_rate': 0.5,
    
    'validation_split': 0.2,
    'early_stopping_patience': 15,
    'reduce_lr_patience': 5,
    'reduce_lr_factor': 0.5,
    
    'data_augmentation': {
        'rotation_range': 15,
        'width_shift_range': 0.15,
        'height_shift_range': 0.15,
        'horizontal_flip': True,
        'zoom_range': 0.1,
        'shear_range': 0.1,
        'fill_mode': 'nearest'
    },
    
    'hard_example_mining': {
        'confidence_threshold': 0.6,
        'boundary_confidence_diff': 0.15,
        'target_emotions': ['Neutral', 'Sad']
    }
}

FER2013_CONFIG = {
    'num_classes': 7,
    'image_size': (48, 48),
    'emotion_labels': ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'],
    
    'fer2013_labels': {
        0: 'Angry',
        1: 'Disgust',
        2: 'Fear',
        3: 'Happy',
        4: 'Sad',
        5: 'Surprise',
        6: 'Neutral'
    }
}
