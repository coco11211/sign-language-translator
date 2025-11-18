"""Configuration settings for the sign language translator system."""

from pathlib import Path
from typing import List, Tuple
import os


class Settings:
    """Central configuration for the sign language translator."""

    # Project paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    MODELS_DIR: Path = DATA_DIR / "models"
    LOGS_DIR: Path = PROJECT_ROOT / "logs"

    # MediaPipe settings
    MEDIAPIPE_CONFIDENCE: float = 0.5
    MEDIAPIPE_TRACKING_CONFIDENCE: float = 0.5

    # Video settings
    VIDEO_WIDTH: int = 640
    VIDEO_HEIGHT: int = 480
    VIDEO_FPS: int = 30

    # Model settings
    SEQUENCE_LENGTH: int = 30  # Number of frames per sequence
    IMG_SIZE: Tuple[int, int] = (224, 224)
    BATCH_SIZE: int = 32
    EPOCHS: int = 100
    LEARNING_RATE: float = 0.001

    # Feature dimensions
    HAND_LANDMARKS: int = 21
    POSE_LANDMARKS: int = 33
    FACE_LANDMARKS: int = 468
    TOTAL_LANDMARKS: int = (HAND_LANDMARKS * 2 * 3) + (POSE_LANDMARKS * 3) + (FACE_LANDMARKS * 3)  # x,y,z for each

    # Training settings
    TRAIN_SPLIT: float = 0.8
    VAL_SPLIT: float = 0.1
    TEST_SPLIT: float = 0.1
    EARLY_STOPPING_PATIENCE: int = 10

    # Data collection settings
    SAMPLES_PER_SIGN: int = 30
    FRAMES_PER_SAMPLE: int = 30

    # Real-time inference settings
    CONFIDENCE_THRESHOLD: float = 0.7
    SMOOTHING_WINDOW: int = 5

    # Common signs to recognize
    SIGNS: List[str] = [
        "hello", "goodbye", "thank_you", "please", "sorry",
        "yes", "no", "help", "stop", "wait",
        "good", "bad", "happy", "sad", "angry",
        "eat", "drink", "sleep", "work", "play",
        "family", "friend", "love", "want", "need",
        "where", "when", "what", "who", "why",
    ]

    # Logging settings
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"

    # TTS settings
    TTS_ENGINE: str = "pyttsx3"  # or "gtts"
    TTS_RATE: int = 150
    TTS_VOLUME: float = 0.9

    @classmethod
    def create_directories(cls) -> None:
        """Create necessary directories if they don't exist."""
        directories = [
            cls.DATA_DIR,
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.MODELS_DIR,
            cls.LOGS_DIR,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_model_path(cls, model_name: str = "sign_language_model.h5") -> Path:
        """Get the path for a model file."""
        return cls.MODELS_DIR / model_name

    @classmethod
    def get_data_path(cls, sign_name: str) -> Path:
        """Get the path for sign data."""
        return cls.RAW_DATA_DIR / sign_name


# Global settings instance
_settings: Settings = None


def get_settings() -> Settings:
    """Get the global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.create_directories()
    return _settings
