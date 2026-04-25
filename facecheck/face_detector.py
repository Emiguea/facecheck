import cv2
import os
from .config import (
    DEFAULT_CASCADE_PATH,
    FACE_DETECTOR_SCALE_FACTOR,
    FACE_DETECTOR_MIN_NEIGHBORS,
    FACE_DETECTOR_MIN_SIZE
)


class FaceDetector:
    def __init__(self, cascade_path=None):
        if cascade_path is None:
            cascade_path = DEFAULT_CASCADE_PATH
        
        if not os.path.exists(cascade_path):
            opencv_cascades = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
            if os.path.exists(opencv_cascades):
                cascade_path = opencv_cascades
            else:
                raise FileNotFoundError(f"Haar cascade file not found at: {cascade_path}")
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise ValueError(f"Failed to load Haar cascade from: {cascade_path}")
        
        self.scale_factor = FACE_DETECTOR_SCALE_FACTOR
        self.min_neighbors = FACE_DETECTOR_MIN_NEIGHBORS
        self.min_size = FACE_DETECTOR_MIN_SIZE
    
    def detect_faces(self, image, scale_factor=None, min_neighbors=None, min_size=None):
        if scale_factor is None:
            scale_factor = self.scale_factor
        if min_neighbors is None:
            min_neighbors = self.min_neighbors
        if min_size is None:
            min_size = self.min_size
        
        gray = self._convert_to_gray(image)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return faces
    
    def detect_faces_with_roi(self, image, scale_factor=None, min_neighbors=None, min_size=None):
        faces = self.detect_faces(image, scale_factor, min_neighbors, min_size)
        face_rois = []
        
        for (x, y, w, h) in faces:
            roi = image[y:y+h, x:x+w]
            face_rois.append({
                'bbox': (x, y, w, h),
                'roi': roi
            })
        
        return face_rois
    
    def _convert_to_gray(self, image):
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def set_parameters(self, scale_factor=None, min_neighbors=None, min_size=None):
        if scale_factor is not None:
            self.scale_factor = scale_factor
        if min_neighbors is not None:
            self.min_neighbors = min_neighbors
        if min_size is not None:
            self.min_size = min_size
