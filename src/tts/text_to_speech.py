"""Text-to-speech conversion using pyttsx3 and gTTS."""

from typing import Optional
import threading
import queue
import tempfile
import os

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

try:
    from gtts import gTTS
    from playsound import playsound
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

from ..config.settings import get_settings
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class TextToSpeech:
    """Text-to-speech conversion with multiple backend support."""

    def __init__(
        self,
        engine: str = "pyttsx3",
        rate: Optional[int] = None,
        volume: Optional[float] = None,
        lang: str = "en",
    ):
        """
        Initialize text-to-speech engine.

        Args:
            engine: TTS engine to use ('pyttsx3' or 'gtts')
            rate: Speech rate (pyttsx3 only)
            volume: Volume level 0.0-1.0 (pyttsx3 only)
            lang: Language code (gtts only)
        """
        self.settings = get_settings()
        self.engine_name = engine
        self.lang = lang

        self.tts_queue = queue.Queue()
        self.worker_thread = None
        self.running = False

        # Initialize engine
        if engine == "pyttsx3":
            if not PYTTSX3_AVAILABLE:
                logger.error("pyttsx3 not available, falling back to gtts")
                self.engine_name = "gtts"
            else:
                self._init_pyttsx3(rate, volume)

        if self.engine_name == "gtts":
            if not GTTS_AVAILABLE:
                logger.error("gTTS not available")
                self.engine = None
            else:
                self.engine = None  # gTTS doesn't need persistent engine

        # Start worker thread for async speaking
        self._start_worker()

        logger.info(f"TextToSpeech initialized with engine: {self.engine_name}")

    def _init_pyttsx3(self, rate: Optional[int] = None, volume: Optional[float] = None):
        """Initialize pyttsx3 engine."""
        try:
            self.engine = pyttsx3.init()

            # Set properties
            if rate is not None:
                self.engine.setProperty('rate', rate)
            else:
                self.engine.setProperty('rate', self.settings.TTS_RATE)

            if volume is not None:
                self.engine.setProperty('volume', volume)
            else:
                self.engine.setProperty('volume', self.settings.TTS_VOLUME)

            logger.info("pyttsx3 engine initialized")

        except Exception as e:
            logger.error(f"Error initializing pyttsx3: {e}")
            self.engine = None

    def _start_worker(self):
        """Start background worker thread for TTS."""
        self.running = True
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

    def _worker(self):
        """Background worker for processing TTS queue."""
        while self.running:
            try:
                text = self.tts_queue.get(timeout=0.1)
                if text is None:  # Sentinel value to stop
                    break
                self._speak_sync(text)
                self.tts_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in TTS worker: {e}")

    def _speak_sync(self, text: str):
        """
        Synchronously speak text.

        Args:
            text: Text to speak
        """
        if not text:
            return

        try:
            if self.engine_name == "pyttsx3" and self.engine:
                self.engine.say(text)
                self.engine.runAndWait()

            elif self.engine_name == "gtts":
                # Create temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
                    temp_file = fp.name

                # Generate speech
                tts = gTTS(text=text, lang=self.lang)
                tts.save(temp_file)

                # Play audio
                try:
                    playsound(temp_file)
                finally:
                    # Clean up temp file
                    try:
                        os.remove(temp_file)
                    except:
                        pass

        except Exception as e:
            logger.error(f"Error speaking text: {e}")

    def speak(self, text: str, blocking: bool = False):
        """
        Speak text using TTS.

        Args:
            text: Text to speak
            blocking: If True, wait for speech to complete
        """
        if not text:
            return

        if blocking:
            self._speak_sync(text)
        else:
            self.tts_queue.put(text)

    def speak_async(self, text: str):
        """
        Asynchronously speak text (non-blocking).

        Args:
            text: Text to speak
        """
        self.speak(text, blocking=False)

    def speak_sync(self, text: str):
        """
        Synchronously speak text (blocking).

        Args:
            text: Text to speak
        """
        self.speak(text, blocking=True)

    def stop(self):
        """Stop the TTS engine and worker thread."""
        self.running = False

        if self.worker_thread and self.worker_thread.is_alive():
            self.tts_queue.put(None)  # Sentinel to stop worker
            self.worker_thread.join(timeout=2.0)

        if self.engine_name == "pyttsx3" and self.engine:
            try:
                self.engine.stop()
            except:
                pass

        logger.info("TextToSpeech stopped")

    def __del__(self):
        """Cleanup on deletion."""
        self.stop()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
