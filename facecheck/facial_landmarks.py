import cv2
import numpy as np
import os
from .config import DEFAULT_LANDMARK_MODEL_PATH


class FacialLandmarks:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = DEFAULT_LANDMARK_MODEL_PATH
        
        self.model_path = model_path
        self.detector = None
        self.predictor = None
        self.face_cascade = None
        self.use_dlib = False
        self.use_opencv_lbf = False
        
        self._init_detector()
        self._init_face_cascade()
    
    def _init_detector(self):
        if os.path.exists(self.model_path):
            try:
                self.predictor = cv2.face.createFacemarkLBF()
                self.predictor.loadModel(self.model_path)
                self.use_opencv_lbf = True
                print(f"OpenCV LBF landmark model loaded from {self.model_path}")
                return
            except Exception as e:
                print(f"Failed to load OpenCV LBF model: {e}")
        
        try:
            import dlib
            dlib_model_path = self.model_path
            if not os.path.exists(dlib_model_path):
                dlib_model_path = 'shape_predictor_68_face_landmarks.dat'
            
            if os.path.exists(dlib_model_path):
                self.detector = dlib.get_frontal_face_detector()
                self.predictor = dlib.shape_predictor(dlib_model_path)
                self.use_dlib = True
                print(f"dlib landmark model loaded from {dlib_model_path}")
                return
        except ImportError:
            pass
        except Exception as e:
            print(f"Failed to load dlib model: {e}")
        
        print("Warning: No facial landmark detector available.")
        print("Install dlib or download the landmark model file for enhanced feature extraction.")
    
    def _init_face_cascade(self):
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            print(f"Warning: Failed to load Haar cascade from {cascade_path}")
            self.face_cascade = None
    
    def detect_landmarks(self, image, face_bbox=None):
        if self.predictor is None:
            return None
        
        if self.use_opencv_lbf:
            return self._detect_with_opencv_lbf(image, face_bbox)
        elif self.use_dlib:
            return self._detect_with_dlib(image, face_bbox)
        else:
            return None
    
    def _detect_with_opencv_lbf(self, image, face_bbox=None):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        if face_bbox is None:
            if self.face_cascade is None:
                return None
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5)
            if len(faces) == 0:
                return None
            face_bbox = faces[0]
        
        x, y, w, h = face_bbox
        faces_array = np.array([[x, y, w, h]], dtype=np.int32)
        
        try:
            _, landmarks = self.predictor.fit(gray, faces_array)
            if landmarks is not None and len(landmarks) > 0:
                return landmarks[0].astype(np.int32)
        except Exception as e:
            print(f"OpenCV LBF detection error: {e}")
        
        return None
    
    def _detect_with_dlib(self, image, face_bbox=None):
        import dlib
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        if face_bbox is None:
            faces = self.detector(gray, 1)
            if len(faces) == 0:
                return None
            face_rect = faces[0]
        else:
            x, y, w, h = face_bbox
            face_rect = dlib.rectangle(x, y, x + w, y + h)
        
        try:
            shape = self.predictor(gray, face_rect)
            landmarks = np.zeros((68, 2), dtype=np.int32)
            for i in range(68):
                landmarks[i] = (shape.part(i).x, shape.part(i).y)
            return landmarks
        except Exception as e:
            print(f"dlib detection error: {e}")
        
        return None
    
    def extract_features(self, landmarks):
        if landmarks is None:
            return None
        
        features = {}
        
        if len(landmarks) == 68:
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            mouth = landmarks[48:68]
            eyebrows = landmarks[17:27]
            nose = landmarks[27:36]
            
            features['eye_aspect_ratio'] = self._calculate_eye_aspect_ratio(left_eye, right_eye)
            features['mouth_aspect_ratio'] = self._calculate_mouth_aspect_ratio(mouth)
            features['eyebrow_distance'] = self._calculate_eyebrow_distance(eyebrows, left_eye, right_eye)
            features['mouth_openness'] = self._calculate_mouth_openness(mouth)
            
            features['landmarks'] = landmarks
        
        return features
    
    def _calculate_eye_aspect_ratio(self, left_eye, right_eye):
        def ear(eye):
            if len(eye) < 6:
                return 0.3
            A = np.linalg.norm(eye[1] - eye[5])
            B = np.linalg.norm(eye[2] - eye[4])
            C = np.linalg.norm(eye[0] - eye[3])
            return (A + B) / (2.0 * C) if C > 0 else 0.3
        
        left_ear = ear(left_eye)
        right_ear = ear(right_eye)
        return (left_ear + right_ear) / 2.0
    
    def _calculate_mouth_aspect_ratio(self, mouth):
        if len(mouth) < 20:
            return 0.0
        
        upper_inner = mouth[50:53]
        lower_inner = mouth[56:59]
        left_corner = mouth[48]
        right_corner = mouth[54]
        
        width = np.linalg.norm(right_corner - left_corner)
        if width == 0:
            return 0.0
        
        avg_height = 0
        count = 0
        for i in range(min(3, len(upper_inner), len(lower_inner))):
            avg_height += np.linalg.norm(upper_inner[i] - lower_inner[i])
            count += 1
        
        if count == 0:
            return 0.0
        
        return (avg_height / count) / width
    
    def _calculate_eyebrow_distance(self, eyebrows, left_eye, right_eye):
        if len(eyebrows) < 10 or len(left_eye) < 6 or len(right_eye) < 6:
            return 0.0
        
        left_eyebrow = eyebrows[0:5]
        right_eyebrow = eyebrows[5:10]
        
        left_eye_center = np.mean(left_eye, axis=0)
        right_eye_center = np.mean(right_eye, axis=0)
        
        left_brow_lowest = np.min(left_eyebrow, axis=0)[1]
        right_brow_lowest = np.min(right_eyebrow, axis=0)[1]
        
        left_distance = left_eye_center[1] - left_brow_lowest
        right_distance = right_eye_center[1] - right_brow_lowest
        
        return (left_distance + right_distance) / 2.0
    
    def _calculate_mouth_openness(self, mouth):
        if len(mouth) < 20:
            return 0.0
        
        upper_lip = mouth[51]
        lower_lip = mouth[57]
        
        return np.linalg.norm(upper_lip - lower_lip)
    
    def draw_landmarks(self, image, landmarks, color=(0, 255, 0), radius=2):
        if landmarks is None:
            return image
        
        output = image.copy()
        for (x, y) in landmarks:
            cv2.circle(output, (int(x), int(y)), radius, color, -1)
        
        return output
    
    def is_available(self):
        return self.predictor is not None and (self.use_dlib or self.use_opencv_lbf)
