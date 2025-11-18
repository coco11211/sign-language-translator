# 🤟 Sign Language Translator

A production-ready, multimodal AI system for real-time sign language recognition using computer vision and deep learning.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🌟 Features

- **Real-time Recognition**: Process live video from webcam with 30+ FPS
- **Multimodal Detection**: Track hands, facial expressions, and body pose using MediaPipe
- **Deep Learning**: CNN-LSTM architecture for accurate temporal gesture recognition
- **Continuous Signing**: Recognize sequences of signs, not just isolated gestures
- **Text-to-Speech**: Convert recognized signs to audio using pyttsx3 or gTTS
- **Web Interface**: User-friendly Streamlit application
- **Data Collection**: Built-in tools to create custom datasets
- **Production-Ready**: Comprehensive logging, error handling, and performance metrics
- **Extensible**: Clean architecture with type hints and thorough documentation

## 🎯 Supported Signs

The system recognizes 30 common signs:
- Greetings: hello, goodbye, thank_you, please, sorry
- Responses: yes, no
- Actions: help, stop, wait
- Emotions: good, bad, happy, sad, angry
- Activities: eat, drink, sleep, work, play
- Relationships: family, friend, love
- Needs: want, need
- Questions: where, when, what, who, why

## 🏗️ Architecture

### System Overview

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌─────────┐
│   Camera    │────▶│   MediaPipe  │────▶│   Feature   │────▶│ CNN-LSTM│
│   Input     │     │   Detection  │     │ Extraction  │     │  Model  │
└─────────────┘     └──────────────┘     └─────────────┘     └─────────┘
                                                                    │
                                                                    ▼
                    ┌─────────────┐     ┌──────────────┐     ┌─────────┐
                    │   Audio     │◀────│   Sentence   │◀────│  Sign   │
                    │   Output    │     │   Builder    │     │ Output  │
                    └─────────────┘     └──────────────┘     └─────────┘
```

### Model Architecture

The CNN-LSTM model consists of:

1. **Input Layer**: Sequences of 30 frames × 1629 features
2. **Convolutional Layers**: Extract spatial patterns from landmarks
   - Conv2D(64) + BatchNorm + MaxPooling + Dropout(0.3)
   - Conv2D(128) + BatchNorm + MaxPooling + Dropout(0.3)
3. **LSTM Layers**: Capture temporal dependencies
   - LSTM(128, return_sequences=True) + Dropout(0.4)
   - LSTM(64) + Dropout(0.4)
4. **Dense Layers**: Classification
   - Dense(128, relu) + BatchNorm + Dropout(0.5)
   - Dense(64, relu) + Dropout(0.3)
   - Dense(num_classes, softmax)

**Total Parameters**: ~2-3M (depending on number of classes)

## 📋 Requirements

- Python 3.8+
- Webcam for real-time recognition
- 4GB+ RAM
- CUDA-compatible GPU (optional, for training)

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/sign-language-translator.git
cd sign-language-translator
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import tensorflow as tf; import cv2; import mediapipe as mp; print('All dependencies installed!')"
```

## 📚 Usage

### Quick Start: Web Interface

The easiest way to use the system:

```bash
streamlit run web/app.py
```

Then:
1. Configure the model path in the sidebar
2. Click "Initialize System"
3. Enable "Start Camera" to begin recognition

### Data Collection

Collect training data for custom signs:

```bash
# Collect data for a single sign
python scripts/collect_data.py --sign hello --samples 30

# Collect data for all default signs
python scripts/collect_data.py --all --samples 30
```

**Instructions**:
- Press `SPACE` to start/stop recording each sample
- Press `q` to quit
- Ensure good lighting and clear hand visibility

### Model Training

Train a model on collected data:

```bash
python scripts/train_model.py --epochs 100 --batch-size 32
```

**Options**:
- `--epochs`: Number of training epochs (default: 100)
- `--batch-size`: Batch size (default: 32)
- `--no-augmentation`: Disable data augmentation
- `--model-name`: Name for saved model

**Training Output**:
- Model saved to `data/models/sign_language_model.h5`
- Training history in `data/models/training_history.json`
- Evaluation results in `data/models/evaluation_results.json`

### Real-time Inference Demo

Run the command-line demo:

```bash
python scripts/inference_demo.py --model data/models/sign_language_model.h5
```

**Controls**:
- `SPACE`: Clear sequence
- `BACKSPACE`: Undo last sign
- `ENTER`: Speak current sequence
- `q`: Quit

**Options**:
- `--model`: Path to trained model
- `--confidence`: Confidence threshold (default: 0.7)
- `--tts-engine`: TTS engine (pyttsx3 or gtts)
- `--no-tts`: Disable text-to-speech

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_detection.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## 📁 Project Structure

```
sign-language-translator/
├── src/                          # Source code
│   ├── config/                   # Configuration management
│   ├── detection/                # MediaPipe landmark detection
│   ├── models/                   # Deep learning models
│   ├── training/                 # Training pipeline
│   ├── inference/                # Real-time inference
│   ├── tts/                      # Text-to-speech
│   └── utils/                    # Utilities
├── web/                          # Streamlit web application
├── scripts/                      # Command-line scripts
│   ├── collect_data.py          # Data collection tool
│   ├── train_model.py           # Training script
│   └── inference_demo.py        # Inference demo
├── tests/                        # Unit tests
├── data/                         # Data directory
│   ├── raw/                     # Raw collected data
│   ├── processed/               # Processed datasets
│   └── models/                  # Trained models
├── docs/                         # Documentation
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## 🔧 Configuration

Edit `src/config/settings.py` to customize:

- Video resolution and FPS
- Model hyperparameters
- Sequence length
- Detection confidence thresholds
- Data augmentation parameters
- Logging settings

Example:

```python
# Custom configuration
SEQUENCE_LENGTH = 30        # Frames per sequence
CONFIDENCE_THRESHOLD = 0.7  # Minimum prediction confidence
BATCH_SIZE = 32            # Training batch size
EPOCHS = 100               # Training epochs
```

## 📊 Performance

### Metrics

- **FPS**: 30+ on modern hardware
- **Latency**: <50ms per frame
- **Accuracy**: 85-95% (depends on training data quality)
- **Model Size**: ~10-15 MB

### Optimization Tips

1. **Use GPU**: Install tensorflow-gpu for faster training
2. **Reduce Resolution**: Lower video resolution for faster processing
3. **Adjust Sequence Length**: Shorter sequences process faster
4. **Model Pruning**: Use smaller model architecture for edge devices

## 🎓 Training Your Own Model

### 1. Collect Data

```bash
python scripts/collect_data.py --all --samples 50 --frames 30
```

Collect at least 30 samples per sign for good results.

### 2. Verify Data

Check that data was collected properly:

```bash
ls -la data/raw/*/
```

### 3. Train Model

```bash
python scripts/train_model.py --epochs 100
```

Monitor training in the console. Look for:
- Increasing accuracy
- Decreasing loss
- Low overfitting (train/val accuracy gap)

### 4. Evaluate

The script automatically evaluates on test data. Good results:
- Test Accuracy > 85%
- Test Top-3 Accuracy > 95%

### 5. Deploy

Use your trained model:

```bash
streamlit run web/app.py
# Or
python scripts/inference_demo.py --model data/models/sign_language_model.h5
```

## 🐛 Troubleshooting

### Common Issues

**Camera not detected**:
```bash
# Test camera
python -c "import cv2; cap = cv2.VideoCapture(0); print('Camera OK' if cap.isOpened() else 'Camera Error')"
```

**MediaPipe errors**:
- Ensure good lighting
- Keep hands visible in frame
- Avoid cluttered backgrounds

**Low accuracy**:
- Collect more training data
- Increase data augmentation
- Train for more epochs
- Check data quality

**Memory errors**:
- Reduce batch size
- Use smaller sequence length
- Close other applications

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- MediaPipe by Google for landmark detection
- TensorFlow team for the deep learning framework
- Sign language community for inspiration

## 📞 Support

- Issues: [GitHub Issues](https://github.com/yourusername/sign-language-translator/issues)
- Documentation: [docs/](docs/)
- Email: support@example.com

## 🗺️ Roadmap

- [ ] Support for more signs (100+)
- [ ] Multiple sign language support (ASL, BSL, etc.)
- [ ] Mobile app (iOS/Android)
- [ ] Real-time translation to other languages
- [ ] Cloud deployment
- [ ] Improved accuracy with Transformer models
- [ ] 3D hand pose estimation

## 📈 Citation

If you use this in research, please cite:

```bibtex
@software{sign_language_translator,
  title={Sign Language Translator: Real-time Multimodal Recognition},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/sign-language-translator}
}
```

---

Made with ❤️ for the sign language community
