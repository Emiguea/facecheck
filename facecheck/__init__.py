from .face_detector import FaceDetector
from .emotion_recognizer import EmotionRecognizer
from .facial_landmarks import FacialLandmarks
from .camera_recognition import CameraRecognizer
from .image_recognition import ImageRecognizer
from .utils import draw_emotion_result, preprocess_face, draw_confidence_bar

__version__ = "1.0.0"
__all__ = [
    "FaceDetector", 
    "EmotionRecognizer", 
    "FacialLandmarks", 
    "CameraRecognizer",
    "ImageRecognizer",
    "draw_emotion_result", 
    "preprocess_face",
    "draw_confidence_bar"
]

try:
    from .training import (
        build_resnet18,
        build_resnet34,
        FER2013DataLoader,
        create_data_generators,
        HardExampleMiner,
        analyze_boundary_cases,
        train_model,
        evaluate_model
    )
    __training_available__ = True
    __all__.extend([
        'build_resnet18',
        'build_resnet34',
        'FER2013DataLoader',
        'create_data_generators',
        'HardExampleMiner',
        'analyze_boundary_cases',
        'train_model',
        'evaluate_model'
    ])
except ImportError:
    __training_available__ = False
