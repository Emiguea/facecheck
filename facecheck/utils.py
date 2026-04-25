import cv2
import numpy as np
from .config import EMOTION_COLORS, IMAGE_SIZE, GRAYSCALE


def preprocess_face(face_image, image_size=None, grayscale=None):
    if image_size is None:
        image_size = IMAGE_SIZE
    if grayscale is None:
        grayscale = GRAYSCALE
    
    if grayscale and len(face_image.shape) == 3:
        face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    
    face_image = cv2.resize(face_image, image_size)
    
    if grayscale:
        face_image = np.expand_dims(face_image, axis=-1)
    
    face_image = face_image.astype('float32') / 255.0
    
    return face_image


def draw_emotion_result(image, bbox, emotion_label, confidence, landmarks=None):
    x, y, w, h = bbox
    
    color = EMOTION_COLORS.get(emotion_label, (0, 255, 0))
    
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    
    text = f"{emotion_label}: {confidence*100:.1f}%"
    cv2.putText(image, text, (x, y - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    if landmarks is not None:
        for (lx, ly) in landmarks:
            cv2.circle(image, (lx, ly), 1, (255, 0, 0), -1)
    
    return image


def draw_confidence_bar(image, all_confidences, x, y, width=200, height=15):
    import numpy as np
    
    emotion_labels = list(all_confidences.keys())
    confidences = list(all_confidences.values())
    
    sorted_indices = np.argsort(confidences)[::-1]
    
    for i, idx in enumerate(sorted_indices[:3]):
        label = emotion_labels[idx]
        conf = confidences[idx]
        
        bar_width = int(conf * width)
        color = EMOTION_COLORS.get(label, (128, 128, 128))
        
        bar_y = y + i * (height + 5)
        
        cv2.rectangle(image, (x, bar_y), (x + width, bar_y + height), (50, 50, 50), -1)
        cv2.rectangle(image, (x, bar_y), (x + bar_width, bar_y + height), color, -1)
        
        text = f"{label}: {conf*100:.1f}%"
        cv2.putText(image, text, (x + 5, bar_y + height - 3),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    return image


def resize_with_aspect_ratio(image, max_width=None, max_height=None):
    h, w = image.shape[:2]
    
    if max_width is None and max_height is None:
        return image
    
    ratio = 1.0
    
    if max_width and w > max_width:
        ratio = max_width / w
    if max_height and h * ratio > max_height:
        ratio = max_height / h
    
    if ratio == 1.0:
        return image
    
    new_width = int(w * ratio)
    new_height = int(h * ratio)
    
    return cv2.resize(image, (new_width, new_height))


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    return image


def save_image(image_path, image):
    cv2.imwrite(image_path, image)
    print(f"Image saved to: {image_path}")
