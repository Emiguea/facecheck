import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from .config import TRAINING_CONFIG


def residual_block(x, filters, kernel_size=3, stride=1, 
                   conv_shortcut=False, dropout_rate=0.0):
    shortcut = x
    
    if conv_shortcut or stride != 1:
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    
    x = layers.Conv2D(filters, kernel_size, strides=stride, padding='same', use_bias=False,
                      kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay']))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    x = layers.Conv2D(filters, kernel_size, padding='same', use_bias=False,
                      kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay']))(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)
    
    return x


def build_resnet18(input_shape=None, num_classes=None, dropout_rate=None, include_top=True):
    if input_shape is None:
        if TRAINING_CONFIG['grayscale']:
            input_shape = (*TRAINING_CONFIG['image_size'], 1)
        else:
            input_shape = (*TRAINING_CONFIG['image_size'], 3)
    
    if num_classes is None:
        num_classes = TRAINING_CONFIG['num_classes']
    
    if dropout_rate is None:
        dropout_rate = TRAINING_CONFIG['dropout_rate']
    
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Conv2D(64, 7, strides=2, padding='same', use_bias=False,
                      kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay']))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
    
    x = residual_block(x, 64, conv_shortcut=True)
    x = residual_block(x, 64)
    
    x = residual_block(x, 128, stride=2, conv_shortcut=True)
    x = residual_block(x, 128)
    
    x = residual_block(x, 256, stride=2, conv_shortcut=True)
    x = residual_block(x, 256)
    
    x = residual_block(x, 512, stride=2, conv_shortcut=True)
    x = residual_block(x, 512)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    if include_top:
        outputs = layers.Dense(num_classes, activation='softmax',
                               kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay']))(x)
        model = models.Model(inputs=inputs, outputs=outputs, name='ResNet18')
        return model
    else:
        model = models.Model(inputs=inputs, outputs=x, name='ResNet18_Base')
        return model


def build_resnet34(input_shape=None, num_classes=None, dropout_rate=None, include_top=True):
    if input_shape is None:
        if TRAINING_CONFIG['grayscale']:
            input_shape = (*TRAINING_CONFIG['image_size'], 1)
        else:
            input_shape = (*TRAINING_CONFIG['image_size'], 3)
    
    if num_classes is None:
        num_classes = TRAINING_CONFIG['num_classes']
    
    if dropout_rate is None:
        dropout_rate = TRAINING_CONFIG['dropout_rate']
    
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Conv2D(64, 7, strides=2, padding='same', use_bias=False,
                      kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay']))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
    
    x = residual_block(x, 64, conv_shortcut=True)
    x = residual_block(x, 64)
    x = residual_block(x, 64)
    
    x = residual_block(x, 128, stride=2, conv_shortcut=True)
    x = residual_block(x, 128)
    x = residual_block(x, 128)
    x = residual_block(x, 128)
    
    x = residual_block(x, 256, stride=2, conv_shortcut=True)
    x = residual_block(x, 256)
    x = residual_block(x, 256)
    x = residual_block(x, 256)
    x = residual_block(x, 256)
    x = residual_block(x, 256)
    
    x = residual_block(x, 512, stride=2, conv_shortcut=True)
    x = residual_block(x, 512)
    x = residual_block(x, 512)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    if include_top:
        outputs = layers.Dense(num_classes, activation='softmax',
                               kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay']))(x)
        model = models.Model(inputs=inputs, outputs=outputs, name='ResNet34')
        return model
    else:
        model = models.Model(inputs=inputs, outputs=x, name='ResNet34_Base')
        return model


def build_simple_cnn(input_shape=None, num_classes=None, dropout_rate=None):
    if input_shape is None:
        if TRAINING_CONFIG['grayscale']:
            input_shape = (*TRAINING_CONFIG['image_size'], 1)
        else:
            input_shape = (*TRAINING_CONFIG['image_size'], 3)
    
    if num_classes is None:
        num_classes = TRAINING_CONFIG['num_classes']
    
    if dropout_rate is None:
        dropout_rate = TRAINING_CONFIG['dropout_rate']
    
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay']),
                      input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay'])),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(dropout_rate / 2),
        
        layers.Conv2D(64, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay'])),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay'])),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(dropout_rate / 2),
        
        layers.Conv2D(128, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay'])),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay'])),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(dropout_rate),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu',
                     kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay'])),
        layers.BatchNormalization(),
        layers.Dropout(dropout_rate),
        layers.Dense(num_classes, activation='softmax',
                     kernel_regularizer=regularizers.l2(TRAINING_CONFIG['weight_decay']))
    ], name='SimpleCNN')
    
    return model


def get_model(model_name='resnet18', **kwargs):
    model_name = model_name.lower()
    
    if model_name == 'resnet18':
        return build_resnet18(**kwargs)
    elif model_name == 'resnet34':
        return build_resnet34(**kwargs)
    elif model_name == 'cnn' or model_name == 'simple_cnn':
        return build_simple_cnn(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}. Available: resnet18, resnet34, cnn")
