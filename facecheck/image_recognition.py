import cv2
import os
from .face_detector import FaceDetector
from .emotion_recognizer import EmotionRecognizer
from .facial_landmarks import FacialLandmarks
from .config import EMOTION_COLORS


class ImageRecognizer:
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
    
    def detect_from_path(self, image_path, show_result=True, save_result=False, output_path=None):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to read image: {image_path}")
        
        return self.detect_from_image(image, show_result, save_result, output_path, image_path)
    
    def detect_from_image(self, image, show_result=True, save_result=False, output_path=None, original_path=None):
        results = []
        output = image.copy()
        
        faces = self.face_detector.detect_faces(image)
        
        for i, (x, y, w, h) in enumerate(faces):
            face_roi = image[y:y+h, x:x+w]
            
            emotion_result = None
            if self.emotion_recognizer.is_model_loaded():
                emotion_result = self.emotion_recognizer.predict(face_roi)
            
            landmarks = None
            features = None
            if self.facial_landmarks.is_available():
                landmarks = self.facial_landmarks.detect_landmarks(image, (x, y, w, h))
                if landmarks is not None:
                    features = self.facial_landmarks.extract_features(landmarks)
            
            result = {
                'face_id': i + 1,
                'bbox': (x, y, w, h),
                'emotion': emotion_result,
                'landmarks': landmarks,
                'features': features
            }
            results.append(result)
            
            self._draw_result(output, result)
        
        if save_result:
            if output_path is None:
                if original_path:
                    base, ext = os.path.splitext(original_path)
                    output_path = f"{base}_result{ext}"
                else:
                    output_path = "result.jpg"
            
            cv2.imwrite(output_path, output)
            print(f"Result saved to: {output_path}")
        
        if show_result:
            self._show_result(output, results)
        
        return output, results
    
    def _draw_result(self, image, result):
        x, y, w, h = result['bbox']
        emotion_result = result['emotion']
        landmarks = result['landmarks']
        face_id = result['face_id']
        
        if emotion_result is not None:
            emotion = emotion_result['emotion']
            confidence = emotion_result['confidence']
            color = EMOTION_COLORS.get(emotion, (0, 255, 0))
        else:
            emotion = "N/A"
            confidence = 0.0
            color = (0, 255, 0)
        
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        
        id_label = f"Face {face_id}"
        cv2.putText(image, id_label, (x, y - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        if emotion_result is not None:
            emotion_label = f"{emotion}: {confidence*100:.1f}%"
            cv2.putText(image, emotion_label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        if landmarks is not None:
            for (lx, ly) in landmarks:
                cv2.circle(image, (lx, ly), 1, (255, 0, 0), -1)
    
    def _show_result(self, image, results):
        print("\n" + "="*50)
        print("Detection Results")
        print("="*50)
        
        if not results:
            print("No faces detected.")
        else:
            for result in results:
                print(f"\nFace {result['face_id']}:")
                print(f"  Bounding Box: {result['bbox']}")
                
                if result['emotion']:
                    emotion = result['emotion']
                    print(f"  Emotion: {emotion['emotion']}")
                    print(f"  Confidence: {emotion['confidence']*100:.1f}%")
                    print(f"\n  All Confidences:")
                    for label, conf in emotion['all_confidences'].items():
                        print(f"    {label}: {conf*100:.2f}%")
                
                if result['features']:
                    print(f"\n  Facial Features:")
                    features = result['features']
                    if 'eye_aspect_ratio' in features:
                        print(f"    Eye Aspect Ratio: {features['eye_aspect_ratio']:.3f}")
                    if 'mouth_aspect_ratio' in features:
                        print(f"    Mouth Aspect Ratio: {features['mouth_aspect_ratio']:.3f}")
                    if 'eyebrow_distance' in features:
                        print(f"    Eyebrow Distance: {features['eyebrow_distance']:.1f}")
                    if 'mouth_openness' in features:
                        print(f"    Mouth Openness: {features['mouth_openness']:.1f}")
        
        print("\n" + "="*50)
        print("Press any key to close the window...")
        print("="*50)
        
        cv2.imshow('Face Emotion Recognition Result', image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def batch_detect(self, image_paths, show_results=False, save_results=True, output_dir=None):
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        all_results = {}
        
        for image_path in image_paths:
            print(f"\nProcessing: {image_path}")
            
            try:
                if save_results and output_dir:
                    filename = os.path.basename(image_path)
                    base, ext = os.path.splitext(filename)
                    output_path = os.path.join(output_dir, f"{base}_result{ext}")
                else:
                    output_path = None
                
                output, results = self.detect_from_path(
                    image_path,
                    show_result=show_results,
                    save_result=save_results,
                    output_path=output_path
                )
                
                all_results[image_path] = results
                
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                all_results[image_path] = None
        
        return all_results
