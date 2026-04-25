# FaceCheck - Face Emotion Recognition System

A real-time face emotion recognition system based on Python and TensorFlow, using OpenCV for face detection and image preprocessing, and Convolutional Neural Networks (CNN) for emotion classification.

## Features

- **Face Detection**: Uses OpenCV Haar Cascade classifier for fast and accurate face detection
- **Emotion Recognition**: CNN-based model for 7-class emotion classification
- **Facial Landmarks**: Optional 68-point facial landmark detection for enhanced feature extraction
- **Real-time Recognition**: Live camera feed with emotion detection and visualization
- **Static Image Detection**: Process images from files with detailed results
- **Batch Processing**: Process multiple images at once
- **Confidence Output**: Detailed confidence scores for all emotion categories

## Supported Emotions

The system recognizes 7 common human emotions:

| Emotion | Color Code |
|---------|------------|
| Angry | Red |
| Disgust | Green |
| Fear | Purple |
| Happy | Yellow |
| Sad | Blue |
| Surprise | Cyan |
| Neutral | Gray |

## Installation

### Prerequisites

- Python 3.7+
- pip (Python package manager)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Optional Dependencies

For enhanced facial landmark detection:

```bash
pip install dlib
```

Note: dlib requires CMake and a C++ compiler installed on your system.

## Quick Start

### Real-time Camera Recognition

```bash
python main.py --mode camera
```

Or with specific camera index:

```bash
python main.py --mode camera --camera-index 1
```

### Static Image Detection

```bash
python main.py --mode image --image path/to/your/image.jpg
```

Save the result:

```bash
python main.py --mode image --image path/to/image.jpg --save --output result.jpg
```

### With Custom Model Paths

```bash
python main.py --mode camera --model-path my_model.h5 --cascade-path custom_cascade.xml
```

## Project Structure

```
facecheck/
├── facecheck/                  # Main package
│   ├── __init__.py            # Package initialization
│   ├── config.py              # Configuration constants
│   ├── face_detector.py       # Face detection module (Haar Cascade)
│   ├── emotion_recognizer.py  # Emotion recognition model
│   ├── facial_landmarks.py    # Facial landmark detection and features
│   ├── camera_recognition.py  # Real-time camera recognition
│   ├── image_recognition.py   # Static image detection
│   ├── utils.py               # Utility functions
│   └── example_usage.py       # Usage examples
├── models/                    # Model files directory
│   └── README.md             # Model documentation
├── main.py                   # Main entry point with CLI
├── requirements.txt          # Dependencies
└── README.md                # This file
```

## Module Usage Examples

### Basic Face Detection

```python
from facecheck import FaceDetector
import cv2

detector = FaceDetector()
image = cv2.imread('image.jpg')
faces = detector.detect_faces(image)

for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)
```

### Emotion Recognition

```python
from facecheck import EmotionRecognizer

recognizer = EmotionRecognizer(model_path='models/emotion_model.h5')
result = recognizer.predict(face_image)

print(f"Emotion: {result['emotion']}")
print(f"Confidence: {result['confidence']*100:.1f}%")

# All confidence scores
for emotion, conf in result['all_confidences'].items():
    print(f"{emotion}: {conf*100:.2f}%")
```

### Real-time Camera Recognition

```python
from facecheck import CameraRecognizer

recognizer = CameraRecognizer(
    model_path='models/emotion_model.h5'
)
recognizer.run(camera_index=0)
```

### Image Recognition

```python
from facecheck import ImageRecognizer

recognizer = ImageRecognizer(
    model_path='models/emotion_model.h5'
)

output, results = recognizer.detect_from_path(
    'image.jpg',
    save_result=True,
    output_path='result.jpg'
)

for result in results:
    print(f"Face {result['face_id']}: {result['emotion']['emotion']}")
```

## Model Requirements

### Emotion Recognition Model

The system expects a TensorFlow/Keras model with the following specifications:

- **Input shape**: (48, 48, 1) for grayscale images
- **Output**: 7 classes (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
- **Format**: HDF5 (.h5) or SavedModel format

### Training Your Own Model

If you want to train your own model, you can use datasets like:

- **FER-2013**: 35,887 grayscale faces (48x48), 7 emotions
- **CK+**: Extended Cohn-Kanade Dataset
- **JAFFE**: Japanese Female Facial Expression

### Facial Landmark Model

For enhanced feature extraction, download the dlib landmark model:

```
http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
```

Extract and place in the `models/` directory.

## Configuration

Edit `facecheck/config.py` to customize:

- `EMOTION_LABELS`: Emotion category names
- `EMOTION_COLORS`: Bounding box colors for each emotion
- `FACE_DETECTOR_*`: Face detection parameters
- `IMAGE_SIZE`: Input image size for the model
- `DEFAULT_*_PATH`: Default paths to model files

## Keyboard Controls (Camera Mode)

| Key | Action |
|-----|--------|
| q | Quit the application |
| s | Save current frame with annotations |

## Output Format

When detecting emotions, each face returns:

```python
{
    'face_id': 1,
    'bbox': (x, y, width, height),
    'emotion': {
        'emotion': 'Happy',
        'confidence': 0.92,
        'all_confidences': {
            'Angry': 0.01,
            'Disgust': 0.005,
            'Fear': 0.02,
            'Happy': 0.92,
            'Sad': 0.015,
            'Surprise': 0.02,
            'Neutral': 0.01
        },
        'emotion_index': 3
    },
    'landmarks': numpy.array([...]),  # If available
    'features': {
        'eye_aspect_ratio': 0.32,
        'mouth_aspect_ratio': 0.15,
        'eyebrow_distance': 45.2,
        'mouth_openness': 12.5
    }
}
```

## Troubleshooting

### Camera Not Opening

- Try different camera indices (0, 1, 2, etc.)
- Check if other applications are using the camera
- Verify camera permissions

### Model Not Loading

- Ensure the model file exists at the specified path
- Check TensorFlow version compatibility
- Verify the model was saved in a compatible format

### No Faces Detected

- Adjust detection parameters in `config.py`:
  - Lower `scale_factor` (e.g., 1.05)
  - Lower `min_neighbors` (e.g., 3)
  - Decrease `min_size`
- Ensure proper lighting conditions
- Face should be clearly visible and facing the camera

## License

See LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
