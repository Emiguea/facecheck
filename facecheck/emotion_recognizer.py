import os
import numpy as np
import cv2
from .config import (
    DEFAULT_MODEL_PATH,
    IMAGE_SIZE,
    GRAYSCALE,
    EMOTION_LABELS
)


class EmotionRecognizer:
    def __init__(self, model_path=None, image_size=None, grayscale=None):
        if model_path is None:
            model_path = DEFAULT_MODEL_PATH
        if image_size is None:
            image_size = IMAGE_SIZE
        if grayscale is None:
            grayscale = GRAYSCALE
        
        self.model_path = model_path
        self.image_size = image_size
        self.grayscale = grayscale
        self.model = None
        self.emotion_labels = EMOTION_LABELS
        
        self._load_model()
    
    def _load_model(self):
        if not os.path.exists(self.model_path):
            print(f"Warning: Model file not found at {self.model_path}")
            print("You can either:")
            print(f"  1. Place a trained model at {self.model_path}")
            print("  2. Use --model-path to specify a different model path")
            print("  3. Train your own model using the training module")
            self.model = None
            return
        
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"Model loaded successfully from {self.model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
    
    def preprocess(self, face_image):
        if self.grayscale and len(face_image.shape) == 3:
            face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        
        face_image = cv2.resize(face_image, self.image_size)
        
        if self.grayscale:
            face_image = np.expand_dims(face_image, axis=-1)
        
        face_image = face_image.astype('float32') / 255.0
        face_image = np.expand_dims(face_image, axis=0)
        
        return face_image
    
    def predict(self, face_image):
        if self.model is None:
            return None
        
        preprocessed = self.preprocess(face_image)
        predictions = self.model.predict(preprocessed, verbose=0)
        
        emotion_index = np.argmax(predictions[0])
        confidence = float(predictions[0][emotion_index])
        emotion_label = self.emotion_labels[emotion_index]
        
        all_confidences = {
            label: float(predictions[0][i])
            for i, label in enumerate(self.emotion_labels)
        }
        
        return {
            'emotion': emotion_label,
            'confidence': confidence,
            'all_confidences': all_confidences,
            'emotion_index': emotion_index
        }
    
    def is_model_loaded(self):
        return self.model is not None
    
    def get_emotion_labels(self):
        return self.emotion_labels
