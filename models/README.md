# Models Directory

This directory should contain the model files used by the face emotion recognition system.

## Required Files (Optional but Recommended)

### 1. Haar Cascade Classifier (for face detection)
- Default: `haarcascade_frontalface_default.xml`
- OpenCV includes this by default at `cv2.data.haarcascades`
- If you want to use a custom cascade, place it here

### 2. Emotion Recognition Model (for emotion classification)
- Default: `emotion_model.h5`
- This should be a trained TensorFlow/Keras CNN model
- The model should accept 48x48 grayscale images and output 7 emotion classes
- Emotion order: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral

### 3. Facial Landmark Model (for enhanced feature extraction)
- Default: `shape_predictor_68_face_landmarks.dat`
- For use with dlib or OpenCV LBF
- Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2

## Model Training

If you need to train your own emotion recognition model, you can use datasets like:
- FER-2013 (35,887 faces, 48x48 grayscale, 7 emotions)
- CK+ (Extended Cohn-Kanade Dataset)
- JAFFE (Japanese Female Facial Expression)

## Notes

- The system will work without the emotion model file, but emotion recognition will be disabled
- Facial landmarks are optional and provide enhanced feature extraction
- You can specify custom paths using command line arguments
