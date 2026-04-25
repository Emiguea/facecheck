EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

EMOTION_COLORS = {
    'Angry': (0, 0, 255),
    'Disgust': (0, 128, 0),
    'Fear': (128, 0, 128),
    'Happy': (0, 255, 255),
    'Sad': (255, 0, 0),
    'Surprise': (255, 255, 0),
    'Neutral': (128, 128, 128)
}

FACE_DETECTOR_SCALE_FACTOR = 1.1
FACE_DETECTOR_MIN_NEIGHBORS = 5
FACE_DETECTOR_MIN_SIZE = (30, 30)

IMAGE_SIZE = (48, 48)
GRAYSCALE = True

DEFAULT_MODEL_PATH = 'models/emotion_model.h5'
DEFAULT_CASCADE_PATH = 'models/haarcascade_frontalface_default.xml'
DEFAULT_LANDMARK_MODEL_PATH = 'models/shape_predictor_68_face_landmarks.dat'
