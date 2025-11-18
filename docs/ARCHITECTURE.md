# System Architecture

## Overview

The Sign Language Translator is built with a modular architecture that separates concerns across detection, feature extraction, model training, and inference components.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        Application Layer                         │
│  ┌──────────────────┐  ┌──────────────────┐  ┌───────────────┐ │
│  │  Web Interface   │  │  CLI Scripts     │  │  REST API     │ │
│  │   (Streamlit)    │  │                  │  │  (Optional)   │ │
│  └──────────────────┘  └──────────────────┘  └───────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                               │
┌─────────────────────────────────────────────────────────────────┐
│                        Service Layer                             │
│  ┌──────────────────┐  ┌──────────────────┐  ┌───────────────┐ │
│  │ Inference Engine │  │  Training        │  │  Data         │ │
│  │ - Predictor      │  │  - Trainer       │  │  Collection   │ │
│  │ - Sequencer      │  │  - Validator     │  │  - Recorder   │ │
│  │ - TTS            │  │  - Evaluator     │  │  - Validator  │ │
│  └──────────────────┘  └──────────────────┘  └───────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                               │
┌─────────────────────────────────────────────────────────────────┐
│                         Core Layer                               │
│  ┌──────────────────┐  ┌──────────────────┐  ┌───────────────┐ │
│  │  Detection       │  │  Models          │  │  Feature      │ │
│  │  - MediaPipe     │  │  - CNN-LSTM      │  │  Extraction   │ │
│  │  - Landmarks     │  │  - Transformer   │  │  - Normalize  │ │
│  └──────────────────┘  └──────────────────┘  └───────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                               │
┌─────────────────────────────────────────────────────────────────┐
│                      Infrastructure Layer                        │
│  ┌──────────────────┐  ┌──────────────────┐  ┌───────────────┐ │
│  │  Configuration   │  │  Logging         │  │  Metrics      │ │
│  │  - Settings      │  │  - Logger        │  │  - Monitor    │ │
│  │  - Environment   │  │  - Handlers      │  │  - Stats      │ │
│  └──────────────────┘  └──────────────────┘  └───────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Detection Module (`src/detection/`)

**Purpose**: Detect and track hand, pose, and face landmarks from video frames.

**Components**:

- **LandmarkDetector**: Wrapper around MediaPipe for multi-modal detection
  - Hand detection (21 landmarks per hand × 2 hands)
  - Pose detection (33 landmarks)
  - Face mesh detection (468 landmarks)
  - Total: 1629 features (coordinates: x, y, z)

- **FeatureExtractor**: Convert landmarks to normalized feature vectors
  - Feature normalization
  - Sequence padding/truncation
  - Velocity and acceleration computation
  - Missing data handling

**Data Flow**:
```
Video Frame → MediaPipe → Raw Landmarks → Feature Vector (1629 dims)
```

### 2. Model Module (`src/models/`)

**Purpose**: Deep learning models for gesture classification.

**Architecture: CNN-LSTM**

```
Input (30, 1629)
    ↓
Reshape → (30, 1629, 1)
    ↓
Conv2D(64) + BatchNorm + MaxPool + Dropout(0.3)
    ↓
Conv2D(128) + BatchNorm + MaxPool + Dropout(0.3)
    ↓
Reshape for LSTM
    ↓
LSTM(128, return_sequences=True) + Dropout(0.4)
    ↓
LSTM(64) + Dropout(0.4)
    ↓
Dense(128) + BatchNorm + Dropout(0.5)
    ↓
Dense(64) + Dropout(0.3)
    ↓
Dense(num_classes, softmax)
    ↓
Output: Probability distribution over signs
```

**Why CNN-LSTM?**

- **CNN layers**: Capture spatial patterns in landmark positions
- **LSTM layers**: Model temporal dependencies in gesture sequences
- **Combination**: Effective for spatiotemporal pattern recognition

**Alternative Architectures** (future work):
- Transformer-based models for better long-range dependencies
- 3D CNNs for direct spatiotemporal convolution
- Attention mechanisms for important frame selection

### 3. Training Module (`src/training/`)

**Purpose**: Data loading, augmentation, and model training.

**Components**:

- **DataAugmentor**: Augment training data
  - Rotation: ±10 degrees
  - Scaling: ±10%
  - Translation: ±5%
  - Noise injection: Gaussian noise
  - Time warping: Speed variation
  - Horizontal flip: Mirror signing

- **SignLanguageDataset**: Data loading and preprocessing
  - Load from directory structure
  - Train/val/test split (80/10/10)
  - Label encoding
  - Augmentation pipeline

- **ModelTrainer**: Training orchestration
  - Training loop
  - Validation
  - Callbacks (early stopping, LR reduction)
  - Metric tracking

**Training Pipeline**:
```
Raw Data → Load → Split → Augment → Batch → Train → Validate → Save
```

### 4. Inference Module (`src/inference/`)

**Purpose**: Real-time prediction and sequence recognition.

**Components**:

- **RealtimePredictor**:
  - Frame processing
  - Sequence buffering (rolling window)
  - Model inference
  - Prediction smoothing (temporal averaging)
  - Performance metrics tracking

- **SequenceRecognizer**:
  - Continuous sign detection
  - Gesture segmentation
  - Stability checking
  - Cooldown period management
  - Sequence building

- **SentenceBuilder**:
  - Grammar rules application
  - Punctuation insertion
  - Sentence formatting

**Recognition Pipeline**:
```
Video → Detect → Extract → Buffer → Predict → Smooth → Recognize → Build Sentence
```

### 5. Text-to-Speech Module (`src/tts/`)

**Purpose**: Convert recognized text to speech.

**Components**:

- **TextToSpeech**: TTS engine wrapper
  - pyttsx3 backend (offline, fast)
  - gTTS backend (online, natural)
  - Async speech queue
  - Rate and volume control

## Data Flow

### Training Flow

```
1. Data Collection
   Camera → MediaPipe → Landmarks → Save to disk

2. Data Loading
   Disk → Load → Normalize → Split

3. Augmentation
   Original → Rotate/Scale/Translate → Augmented Dataset

4. Training
   Batches → CNN-LSTM → Loss → Backprop → Update Weights

5. Validation
   Val Data → Model → Predictions → Metrics

6. Save
   Best Model → Disk
```

### Inference Flow

```
1. Frame Capture
   Camera → OpenCV → RGB Frame

2. Detection
   Frame → MediaPipe → Landmarks

3. Feature Extraction
   Landmarks → Normalize → Features (1629)

4. Buffering
   Features → Rolling Buffer (30 frames)

5. Prediction
   Buffer → CNN-LSTM → Probabilities

6. Smoothing
   Recent Predictions → Temporal Average → Final Prediction

7. Sequence Recognition
   Predictions → Stability Check → Add to Sequence

8. Output
   Sequence → Sentence → TTS → Audio
```

## Design Patterns

### 1. Factory Pattern

Used for model creation:

```python
model = create_cnn_lstm_model(num_classes=30)
```

### 2. Strategy Pattern

Different TTS engines:

```python
tts = TextToSpeech(engine="pyttsx3")  # or "gtts"
```

### 3. Observer Pattern

Metrics tracking:

```python
metrics.update_fps()
metrics.add_inference_time(time)
```

### 4. Context Manager

Resource management:

```python
with LandmarkDetector() as detector:
    result = detector.process_frame(frame)
```

## Performance Considerations

### 1. Real-time Processing

**Target**: 30 FPS minimum

**Optimizations**:
- MediaPipe GPU acceleration
- Efficient numpy operations
- Model inference batching
- Frame skipping if needed

### 2. Memory Management

**Constraints**: ~2GB RAM for inference

**Techniques**:
- Rolling buffers (deque)
- Lazy loading
- Model quantization (future)
- Resource cleanup

### 3. Model Efficiency

**Size**: ~10-15 MB

**Speed**: <50ms inference

**Techniques**:
- Dropout for regularization
- BatchNormalization for stability
- Moderate model depth
- Efficient architecture

## Scalability

### Horizontal Scaling

- **Web API**: Flask/FastAPI for REST endpoints
- **Load Balancing**: Multiple inference workers
- **Caching**: Model and feature caching

### Vertical Scaling

- **GPU Acceleration**: CUDA for training/inference
- **Model Optimization**: TensorRT, ONNX
- **Batch Processing**: Process multiple streams

## Security Considerations

### Data Privacy

- Local processing (no cloud upload)
- Encrypted model storage (optional)
- User data anonymization

### Model Security

- Model versioning
- Checksum verification
- Secure model distribution

## Extensibility

### Adding New Signs

1. Collect data: `collect_data.py --sign new_sign`
2. Update config: Add to `SIGNS` list
3. Retrain: `train_model.py`

### Custom Models

1. Implement in `src/models/`
2. Inherit from base model class
3. Register in factory

### New Features

1. Add detector in `src/detection/`
2. Update feature extractor
3. Retrain with new features

## Testing Strategy

### Unit Tests

- Individual component testing
- Mock external dependencies
- Edge case coverage

### Integration Tests

- End-to-end pipeline testing
- Multi-component interaction
- Performance benchmarks

### System Tests

- Real camera testing
- User acceptance testing
- Stress testing

## Deployment

### Local Deployment

```bash
streamlit run web/app.py
```

### Docker Deployment

```dockerfile
FROM python:3.8
COPY . /app
RUN pip install -r requirements.txt
CMD ["streamlit", "run", "web/app.py"]
```

### Cloud Deployment

- AWS: EC2 + S3 for models
- GCP: Compute Engine + Cloud Storage
- Azure: VM + Blob Storage

## Monitoring

### Metrics Tracked

- FPS (frames per second)
- Inference latency
- Detection latency
- Prediction confidence
- Sequence length
- Error rates

### Logging

- Structured logging (JSON)
- Log levels (DEBUG, INFO, WARNING, ERROR)
- Rotation and retention
- Remote logging (optional)

## Future Enhancements

1. **Transformer Models**: Better temporal modeling
2. **3D Pose**: Depth information
3. **Multi-language**: Support for different sign languages
4. **Mobile Deployment**: iOS/Android apps
5. **Edge Devices**: Raspberry Pi, Jetson Nano
6. **Real-time Translation**: Sign to multiple languages
7. **Gesture Editor**: Visual gesture creation tool
8. **Federated Learning**: Privacy-preserving training

## References

- MediaPipe: https://google.github.io/mediapipe/
- TensorFlow: https://www.tensorflow.org/
- Sign Language Research Papers
- Computer Vision Best Practices
