#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Example usage of Face Emotion Recognition System
"""

import cv2
from facecheck import FaceDetector, EmotionRecognizer, FacialLandmarks
from facecheck import CameraRecognizer, ImageRecognizer
from facecheck import draw_emotion_result, draw_confidence_bar


def example_face_detection():
    print("\n" + "="*50)
    print("Example 1: Basic Face Detection")
    print("="*50)
    
    detector = FaceDetector()
    
    print("Face detector initialized successfully")
    print(f"Default parameters:")
    print(f"  Scale factor: {detector.scale_factor}")
    print(f"  Min neighbors: {detector.min_neighbors}")
    print(f"  Min size: {detector.min_size}")
    
    print("\nTo use:")
    print("  image = cv2.imread('image.jpg')")
    print("  faces = detector.detect_faces(image)")
    print("  for (x, y, w, h) in faces:")
    print("      cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)")


def example_emotion_recognition():
    print("\n" + "="*50)
    print("Example 2: Emotion Recognition")
    print("="*50)
    
    try:
        recognizer = EmotionRecognizer()
        
        if recognizer.is_model_loaded():
            print("Emotion recognition model loaded successfully")
            print(f"Supported emotions: {recognizer.get_emotion_labels()}")
            
            print("\nTo use:")
            print("  face_image = cv2.imread('face.jpg')")
            print("  result = recognizer.predict(face_image)")
            print("  print(f\"Emotion: {result['emotion']}\")")
            print("  print(f\"Confidence: {result['confidence']*100:.1f}%\")")
        else:
            print("Model not loaded. Please provide a valid model path.")
            
    except Exception as e:
        print(f"Note: {e}")
        print("You need a trained emotion recognition model to use this feature.")


def example_facial_landmarks():
    print("\n" + "="*50)
    print("Example 3: Facial Landmarks Detection")
    print("="*50)
    
    landmarks = FacialLandmarks()
    
    if landmarks.is_available():
        print("Facial landmarks detector available")
        
        print("\nSupported features:")
        print("  - 68 facial landmarks detection")
        print("  - Eye Aspect Ratio (EAR)")
        print("  - Mouth Aspect Ratio (MAR)")
        print("  - Eyebrow distance")
        print("  - Mouth openness")
        
        print("\nTo use:")
        print("  image = cv2.imread('image.jpg')")
        print("  points = landmarks.detect_landmarks(image, face_bbox)")
        print("  features = landmarks.extract_features(points)")
    else:
        print("Facial landmarks detector not available.")
        print("Install dlib or download the landmark model for enhanced features.")


def example_camera_recognition():
    print("\n" + "="*50)
    print("Example 4: Real-time Camera Recognition")
    print("="*50)
    
    print("To run real-time recognition:")
    print("  recognizer = CameraRecognizer()")
    print("  recognizer.run(camera_index=0)")
    print("\nKeyboard controls:")
    print("  'q' - Quit")
    print("  's' - Save current frame")
    
    print("\nOr from command line:")
    print("  python main.py --mode camera")
    print("  python main.py --mode camera --camera-index 1")


def example_image_recognition():
    print("\n" + "="*50)
    print("Example 5: Static Image Recognition")
    print("="*50)
    
    print("To detect emotions in an image:")
    print("  recognizer = ImageRecognizer()")
    print("  output, results = recognizer.detect_from_path('image.jpg')")
    print("\nOr with save option:")
    print("  output, results = recognizer.detect_from_path('image.jpg',")
    print("      save_result=True, output_path='result.jpg')")
    
    print("\nFrom command line:")
    print("  python main.py --mode image --image test.jpg")
    print("  python main.py --mode image --image test.jpg --save --output result.jpg")


def example_advanced_usage():
    print("\n" + "="*50)
    print("Example 6: Advanced Usage with Custom Models")
    print("="*50)
    
    print("Using custom model paths:")
    print("  from facecheck import CameraRecognizer")
    print("  ")
    print("  recognizer = CameraRecognizer(")
    print("      cascade_path='custom_cascade.xml',")
    print("      model_path='my_emotion_model.h5',")
    print("      landmark_path='shape_predictor_68_face_landmarks.dat'")
    print("  )")
    print("  ")
    print("  recognizer.run()")
    
    print("\nBatch image processing:")
    print("  from facecheck import ImageRecognizer")
    print("  ")
    print("  recognizer = ImageRecognizer()")
    print("  image_paths = ['img1.jpg', 'img2.jpg', 'img3.jpg']")
    print("  all_results = recognizer.batch_detect(")
    print("      image_paths,")
    print("      save_results=True,")
    print("      output_dir='results/'")
    print("  )")


def main():
    print("="*60)
    print("Face Emotion Recognition System - Usage Examples")
    print("="*60)
    
    example_face_detection()
    example_emotion_recognition()
    example_facial_landmarks()
    example_camera_recognition()
    example_image_recognition()
    example_advanced_usage()
    
    print("\n" + "="*60)
    print("Quick Start:")
    print("="*60)
    print("\n1. Install dependencies:")
    print("   pip install -r requirements.txt")
    print("\n2. Real-time camera recognition:")
    print("   python main.py --mode camera")
    print("\n3. Static image detection:")
    print("   python main.py --mode image --image your_image.jpg")
    print("\n4. With custom model:")
    print("   python main.py --mode camera --model-path your_model.h5")
    print("\n" + "="*60)


if __name__ == '__main__':
    main()
