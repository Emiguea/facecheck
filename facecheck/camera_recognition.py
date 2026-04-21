import cv2
import numpy as np
import time
from .face_detector import FaceDetector
from .emotion_recognizer import EmotionRecognizer
from .facial_landmarks import FacialLandmarks
from .config import EMOTION_COLORS


class CameraRecognizer:
    def __init__(self, face_detector=None, emotion_recognizer=None, facial_landmarks=None,
                 cascade_path=None, model_path=None, landmark_path=None):
        if face_detector is None:
            self.face_detector = FaceDetector(cascade_path=cascade_path)
        else:
            self.face_detector = face_detector
        
        if emotion_recognizer is None:
            self.emotion_recognizer = EmotionRecognizer(model_path=model_path)
        else:
            self.emotion_recognizer = emotion_recognizer
        
        if facial_landmarks is None:
            self.facial_landmarks = FacialLandmarks(model_path=landmark_path)
        else:
            self.facial_landmarks = facial_landmarks
        
        self.cap = None
        self.is_running = False
        self.fps = 0
    
    def start_camera(self, camera_index=0):
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open camera with index {camera_index}")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.is_running = True
        print(f"Camera {camera_index} started successfully")
    
    def stop_camera(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.is_running = False
        cv2.destroyAllWindows()
        print("Camera stopped")
    
    def process_frame(self, frame):
        output = frame.copy()
        
        faces = self.face_detector.detect_faces(frame)
        
        results = []
        
        for (x, y, w, h) in faces:
            face_roi = frame[y:y+h, x:x+w]
            
            emotion_result = None
            if self.emotion_recognizer.is_model_loaded():
                emotion_result = self.emotion_recognizer.predict(face_roi)
            
            landmarks = None
            features = None
            if self.facial_landmarks.is_available():
                landmarks = self.facial_landmarks.detect_landmarks(frame, (x, y, w, h))
                if landmarks is not None:
                    features = self.facial_landmarks.extract_features(landmarks)
            
            result = {
                'bbox': (x, y, w, h),
                'emotion': emotion_result,
                'landmarks': landmarks,
                'features': features
            }
            results.append(result)
            
            self._draw_result(output, result)
        
        return output, results
    
    def _draw_result(self, image, result):
        x, y, w, h = result['bbox']
        emotion_result = result['emotion']
        landmarks = result['landmarks']
        
        if emotion_result is not None:
            emotion = emotion_result['emotion']
            confidence = emotion_result['confidence']
            color = EMOTION_COLORS.get(emotion, (0, 255, 0))
        else:
            emotion = "N/A"
            confidence = 0.0
            color = (0, 255, 0)
        
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        
        if emotion_result is not None:
            label = f"{emotion}: {confidence*100:.1f}%"
            cv2.putText(image, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        if landmarks is not None:
            for (lx, ly) in landmarks:
                cv2.circle(image, (lx, ly), 1, (255, 0, 0), -1)
    
    def run(self, camera_index=0, show_landmarks=True, show_confidence=True):
        try:
            self.start_camera(camera_index)
        except ValueError as e:
            print(e)
            return
        
        print("Running real-time emotion recognition...")
        print("Press 'q' to quit")
        print("Press 's' to save current frame")
        
        saved_frame_count = 0
        
        prev_time = time.time()
        fps_update_interval = 0.5
        frames_since_update = 0
        
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to read frame")
                break
            
            processed_frame, results = self.process_frame(frame)
            
            current_time = time.time()
            frames_since_update += 1
            
            elapsed = current_time - prev_time
            if elapsed >= fps_update_interval:
                self.fps = frames_since_update / elapsed
                prev_time = current_time
                frames_since_update = 0
            
            fps_text = f"FPS: {self.fps:.1f}"
            cv2.putText(processed_frame, fps_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            face_count = len(results)
            cv2.putText(processed_frame, f"Faces: {face_count}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Face Emotion Recognition', processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                saved_frame_count += 1
                filename = f"saved_frame_{saved_frame_count}.jpg"
                cv2.imwrite(filename, processed_frame)
                print(f"Frame saved as {filename}")
                
                if results:
                    for i, result in enumerate(results):
                        print(f"\nFace {i+1}:")
                        if result['emotion']:
                            print(f"  Emotion: {result['emotion']['emotion']}")
                            print(f"  Confidence: {result['emotion']['confidence']*100:.1f}%")
                        if result['features']:
                            print(f"  Features: {result['features']}")
        
        self.stop_camera()
    
    def get_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return None
        
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        return frame
