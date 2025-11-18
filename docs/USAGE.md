# Usage Guide

Complete guide to using the Sign Language Translator system.

## Table of Contents

1. [Getting Started](#getting-started)
2. [Data Collection](#data-collection)
3. [Model Training](#model-training)
4. [Real-time Recognition](#real-time-recognition)
5. [Web Interface](#web-interface)
6. [Advanced Usage](#advanced-usage)
7. [Tips and Best Practices](#tips-and-best-practices)

## Getting Started

### Prerequisites

Before starting, ensure you have:
- Python 3.8 or higher installed
- A working webcam
- 4GB+ RAM
- Internet connection (for initial setup)

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/sign-language-translator.git
cd sign-language-translator

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Verify Installation

```bash
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import mediapipe as mp; print('MediaPipe:', mp.__version__)"
```

## Data Collection

### Overview

The data collection tool helps you create custom sign language datasets.

### Basic Usage

Collect data for a single sign:

```bash
python scripts/collect_data.py --sign hello --samples 30 --frames 30
```

**Parameters**:
- `--sign`: Name of the sign to collect
- `--samples`: Number of samples per sign (default: 30)
- `--frames`: Frames per sample (default: 30)

### Collecting All Default Signs

```bash
python scripts/collect_data.py --all --samples 30
```

This will collect data for all 30 default signs.

### During Collection

**Interface**:
- Video feed shows your camera
- Landmark overlays on detected features
- Status indicators show recording state

**Controls**:
- `SPACE`: Start/stop recording
- `q`: Quit and move to next sign

**Tips**:
1. **Lighting**: Use good, even lighting
2. **Background**: Plain background works best
3. **Position**: Keep hands in frame
4. **Variation**: Vary speed and position slightly
5. **Consistency**: Maintain sign clarity

### Example Session

```bash
$ python scripts/collect_data.py --sign thank_you --samples 5

[INFO] Collecting data for sign: thank_you
[INFO] Press SPACE to start/stop recording
[INFO] Press 'q' to quit

# Press SPACE to start recording
[INFO] Recording sample 1...
[INFO] Saved sample 1 to data/raw/thank_you/sample_000.npy

# Repeat 4 more times
# Press 'q' when done

[INFO] Data collection completed. Collected 5 samples
```

### Data Structure

Collected data is saved in:

```
data/raw/
  ├── hello/
  │   ├── sample_000.npy
  │   ├── sample_001.npy
  │   └── ...
  ├── goodbye/
  │   └── ...
  └── ...
```

Each `.npy` file contains:
- Shape: (30, 1629)
- 30 frames of landmark data
- 1629 features per frame

## Model Training

### Basic Training

```bash
python scripts/train_model.py
```

This uses default parameters from `src/config/settings.py`.

### Custom Training

```bash
python scripts/train_model.py \
  --epochs 150 \
  --batch-size 64 \
  --model-name my_model.h5
```

**Parameters**:
- `--epochs`: Training epochs (default: 100)
- `--batch-size`: Batch size (default: 32)
- `--no-augmentation`: Disable data augmentation
- `--model-name`: Output model name

### Training Process

1. **Data Loading**:
   ```
   Loading dataset...
   Loaded 900 sequences with 30 unique labels
   ```

2. **Dataset Split**:
   ```
   Dataset split - Train: 720, Val: 90, Test: 90
   ```

3. **Model Summary**:
   ```
   Model: "sign_language_model"
   Total params: 2,345,678
   Trainable params: 2,340,000
   ```

4. **Training**:
   ```
   Epoch 1/100
   23/23 [======] - 45s - loss: 3.2145 - accuracy: 0.1234
   Epoch 2/100
   23/23 [======] - 42s - loss: 2.8901 - accuracy: 0.2345
   ...
   ```

5. **Evaluation**:
   ```
   Test Accuracy: 0.8934
   Test Loss: 0.3456
   Test Top-3 Accuracy: 0.9567
   ```

### Monitoring Training

**Good Training**:
- Loss decreases steadily
- Accuracy increases
- Val accuracy close to train accuracy

**Signs of Overfitting**:
- Train accuracy >> Val accuracy
- Val loss increases while train loss decreases

**Solutions**:
- Collect more data
- Increase dropout
- Enable data augmentation
- Reduce model complexity

### Training Outputs

After training, you'll find:

```
data/models/
  ├── sign_language_model.h5      # Trained model
  ├── best_model.h5                # Best checkpoint
  ├── class_names.json             # Label mapping
  ├── training_history.json        # Training metrics
  └── evaluation_results.json      # Test results
```

## Real-time Recognition

### Command-Line Demo

```bash
python scripts/inference_demo.py
```

### With Custom Model

```bash
python scripts/inference_demo.py --model data/models/my_model.h5
```

### Full Options

```bash
python scripts/inference_demo.py \
  --model data/models/sign_language_model.h5 \
  --confidence 0.75 \
  --tts-engine pyttsx3
```

**Parameters**:
- `--model`: Path to model file
- `--confidence`: Confidence threshold (0.0-1.0)
- `--tts-engine`: TTS engine (pyttsx3/gtts)
- `--no-tts`: Disable text-to-speech

### Interface

**Display**:
- Live video with landmark overlays
- Current prediction and confidence
- Recognized sequence
- Performance metrics (FPS)

**Controls**:
- `SPACE`: Clear sequence
- `BACKSPACE`: Undo last sign
- `ENTER`: Speak sequence
- `q`: Quit

### Example Session

```bash
$ python scripts/inference_demo.py

[INFO] Initializing sign language recognition demo...
[INFO] Text-to-speech enabled (engine: pyttsx3)

Controls:
  SPACE - Clear sequence
  BACKSPACE - Undo last sign
  ENTER - Speak current sequence
  'q' - Quit

# Sign "hello"
[INFO] New sign detected: hello

# Sign "how"
[INFO] New sign detected: how

# Sign "are"
[INFO] New sign detected: are

# Sign "you"
[INFO] New sign detected: you

# Press ENTER to speak
[INFO] Speaking: Hello how are you?

# Press SPACE to clear
[INFO] Sequence cleared
```

## Web Interface

### Starting the App

```bash
streamlit run web/app.py
```

This opens a browser window at `http://localhost:8501`.

### Using the Interface

#### 1. Sidebar Configuration

**Model Setup**:
1. Enter model path (or use default)
2. Adjust confidence threshold
3. Enable/disable TTS
4. Click "Initialize System"

**Status**:
- Green: System ready
- Yellow: Not initialized

#### 2. Live Recognition Tab

**Starting Recognition**:
1. Click "Start Camera" checkbox
2. Begin signing
3. Watch predictions appear

**Controls**:
- 🔄 Clear Sequence: Reset recognized signs
- ⬅️ Undo Last: Remove last sign
- 🔊 Speak Sequence: Read out loud

**Display Areas**:
- **Video**: Live feed with landmarks
- **Current Prediction**: Active sign
- **Sequence**: List of recognized signs
- **Sentence**: Formatted output

#### 3. About Tab

Information about:
- System features
- Technology stack
- Model architecture
- Supported signs

#### 4. Settings Tab

**Adjust**:
- Minimum confidence
- Stable frames required
- Cooldown period

**View**:
- System information
- Configuration values

### Tips for Best Results

**Camera Setup**:
- Position camera at chest level
- Ensure full arm visibility
- Use neutral background

**Lighting**:
- Front lighting preferred
- Avoid backlighting
- Even illumination

**Signing**:
- Clear, deliberate movements
- Pause between signs
- Consistent speed

## Advanced Usage

### Custom Configuration

Edit `src/config/settings.py`:

```python
class Settings:
    # Adjust sequence length
    SEQUENCE_LENGTH = 45  # Longer sequences

    # Change confidence threshold
    CONFIDENCE_THRESHOLD = 0.8  # Stricter

    # Modify video settings
    VIDEO_WIDTH = 1280
    VIDEO_HEIGHT = 720
```

### Programmatic Usage

```python
from src.inference.realtime_predictor import RealtimePredictor
import cv2

# Initialize predictor
predictor = RealtimePredictor(
    model_path="data/models/sign_language_model.h5",
    confidence_threshold=0.7
)

# Process video
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    # Get prediction
    output_frame, prediction = predictor.process_frame(frame)

    if prediction:
        print(f"Sign: {prediction['label']}, "
              f"Confidence: {prediction['confidence']:.2f}")

    cv2.imshow('Recognition', output_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
predictor.release()
```

### Batch Processing

Process pre-recorded videos:

```python
from src.detection.landmark_detector import LandmarkDetector
from src.detection.feature_extractor import FeatureExtractor
import cv2

detector = LandmarkDetector()
extractor = FeatureExtractor()

cap = cv2.VideoCapture('video.mp4')
features = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    result = detector.process_frame(frame)
    feat = extractor.extract_features(result)
    features.append(feat)

cap.release()
detector.release()

# Process features...
```

## Tips and Best Practices

### Data Collection

1. **Quality over Quantity**: 30 good samples > 100 poor samples
2. **Consistency**: Same lighting and background
3. **Variation**: Slight variations in speed/position
4. **Validation**: Review collected data
5. **Backup**: Save raw data regularly

### Training

1. **Start Simple**: Train on few signs first
2. **Monitor Metrics**: Watch for overfitting
3. **Use Augmentation**: Improves generalization
4. **Early Stopping**: Prevents overfitting
5. **Save Checkpoints**: Don't lose best model

### Recognition

1. **Calibration**: Test in target environment
2. **Threshold Tuning**: Adjust for accuracy/speed tradeoff
3. **Sequence Length**: Longer = more accurate but slower
4. **Error Handling**: Provide undo/clear options
5. **User Feedback**: Show confidence scores

### Performance

1. **GPU Usage**: Enable for training
2. **Frame Skip**: If FPS drops
3. **Resolution**: Lower for faster processing
4. **Model Size**: Smaller for edge devices
5. **Profiling**: Identify bottlenecks

### Debugging

1. **Enable Logging**: Set `LOG_LEVEL=DEBUG`
2. **Check Data**: Verify data quality
3. **Test Components**: Use unit tests
4. **Monitor Metrics**: Track FPS, latency
5. **Incremental Testing**: Test each component

## Troubleshooting

### Camera Issues

**Problem**: Camera not detected

**Solution**:
```bash
# Test camera
python -c "import cv2; cap = cv2.VideoCapture(0); print(cap.isOpened())"

# Try different camera index
cap = cv2.VideoCapture(1)  # or 2, 3, etc.
```

### MediaPipe Issues

**Problem**: No landmarks detected

**Checklist**:
- [ ] Adequate lighting
- [ ] Hands visible in frame
- [ ] Camera working
- [ ] Background not too busy

### Training Issues

**Problem**: Low accuracy

**Solutions**:
- Collect more data (50+ samples per sign)
- Check data quality
- Increase epochs
- Enable augmentation
- Try different model architecture

**Problem**: Overfitting

**Solutions**:
- Enable data augmentation
- Increase dropout rates
- Reduce model complexity
- Collect more diverse data

### Inference Issues

**Problem**: Low FPS

**Solutions**:
- Lower video resolution
- Reduce sequence length
- Use GPU
- Close other applications

**Problem**: Incorrect predictions

**Solutions**:
- Increase confidence threshold
- Collect more training data
- Retrain model
- Check camera quality

## Next Steps

After mastering the basics:

1. **Create Custom Signs**: Add your own signs
2. **Optimize Model**: Tune hyperparameters
3. **Deploy Application**: Share with users
4. **Contribute**: Submit improvements
5. **Explore Research**: Latest sign language recognition papers

## Support

- **Documentation**: Check `docs/` folder
- **Issues**: GitHub Issues
- **Community**: Join discussions
- **Email**: support@example.com

## Resources

- [MediaPipe Documentation](https://google.github.io/mediapipe/)
- [TensorFlow Tutorials](https://www.tensorflow.org/tutorials)
- [Sign Language Datasets](https://github.com/topics/sign-language-dataset)
- [Computer Vision Resources](https://github.com/jbhuang0604/awesome-computer-vision)
