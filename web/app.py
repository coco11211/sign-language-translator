"""Streamlit web application for sign language recognition."""

import sys
from pathlib import Path
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.inference.realtime_predictor import RealtimePredictor
from src.inference.sequence_recognizer import SequenceRecognizer, SentenceBuilder
from src.tts.text_to_speech import TextToSpeech
from src.utils.logging_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


# Page configuration
st.set_page_config(
    page_title="Sign Language Translator",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)


class SignLanguageApp:
    """Main Streamlit application class."""

    def __init__(self):
        """Initialize the application."""
        self.settings = get_settings()

        # Initialize session state
        if 'predictor' not in st.session_state:
            st.session_state.predictor = None

        if 'sequence_recognizer' not in st.session_state:
            st.session_state.sequence_recognizer = SequenceRecognizer()

        if 'sentence_builder' not in st.session_state:
            st.session_state.sentence_builder = SentenceBuilder()

        if 'tts' not in st.session_state:
            st.session_state.tts = None

        if 'recognized_sequence' not in st.session_state:
            st.session_state.recognized_sequence = []

    def run(self):
        """Run the main application."""
        st.title("🤟 Sign Language Translator")
        st.markdown("### Real-time multimodal sign language recognition")

        # Sidebar
        self.render_sidebar()

        # Main content
        tab1, tab2, tab3 = st.tabs(["📹 Live Recognition", "📊 About", "⚙️ Settings"])

        with tab1:
            self.render_live_recognition()

        with tab2:
            self.render_about()

        with tab3:
            self.render_settings()

    def render_sidebar(self):
        """Render the sidebar."""
        with st.sidebar:
            st.header("Model Configuration")

            # Model selection
            model_path = st.text_input(
                "Model Path",
                value=str(self.settings.get_model_path("sign_language_model.h5")),
                help="Path to the trained model file"
            )

            # Confidence threshold
            confidence = st.slider(
                "Confidence Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.05,
                help="Minimum confidence for accepting predictions"
            )

            # TTS settings
            st.header("Text-to-Speech")

            enable_tts = st.checkbox("Enable TTS", value=True)

            tts_engine = st.selectbox(
                "TTS Engine",
                options=["pyttsx3", "gtts"],
                index=0,
            )

            # Initialize button
            if st.button("Initialize System", type="primary"):
                self.initialize_system(model_path, confidence, enable_tts, tts_engine)

            # System status
            st.header("System Status")

            if st.session_state.predictor is not None:
                st.success("✅ System Ready")
            else:
                st.warning("⚠️ System Not Initialized")

            # Statistics
            if st.session_state.predictor is not None:
                st.header("Statistics")
                metrics = st.session_state.predictor.get_metrics()

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("FPS", f"{metrics['avg_fps']:.1f}")
                with col2:
                    st.metric("Latency", f"{metrics['total_latency_ms']:.1f}ms")

    def initialize_system(self, model_path, confidence, enable_tts, tts_engine):
        """Initialize the recognition system."""
        try:
            with st.spinner("Initializing system..."):
                # Check if model exists
                if not Path(model_path).exists():
                    st.error(f"Model not found: {model_path}")
                    st.info("Please train a model first or check the path.")
                    return

                # Initialize predictor
                st.session_state.predictor = RealtimePredictor(
                    model_path=model_path,
                    confidence_threshold=confidence,
                )

                # Initialize TTS
                if enable_tts:
                    try:
                        st.session_state.tts = TextToSpeech(engine=tts_engine)
                    except Exception as e:
                        st.warning(f"TTS initialization failed: {e}")
                        st.session_state.tts = None
                else:
                    st.session_state.tts = None

                st.success("System initialized successfully!")

        except Exception as e:
            st.error(f"Initialization failed: {e}")
            logger.error(f"Initialization error: {e}")

    def render_live_recognition(self):
        """Render the live recognition tab."""
        if st.session_state.predictor is None:
            st.warning("⚠️ Please initialize the system from the sidebar first.")
            return

        st.subheader("Live Camera Feed")

        # Control buttons
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if st.button("🔄 Clear Sequence"):
                st.session_state.sequence_recognizer.clear_sequence()
                st.session_state.recognized_sequence = []

        with col2:
            if st.button("⬅️ Undo Last"):
                st.session_state.sequence_recognizer.undo_last_sign()

        with col3:
            if st.button("🔊 Speak Sequence"):
                self.speak_sequence()

        with col4:
            start_camera = st.checkbox("Start Camera", value=False)

        # Display area
        col_video, col_info = st.columns([2, 1])

        with col_video:
            video_placeholder = st.empty()

        with col_info:
            st.subheader("Current Prediction")
            prediction_placeholder = st.empty()

            st.subheader("Recognized Sequence")
            sequence_placeholder = st.empty()

            st.subheader("Sentence")
            sentence_placeholder = st.empty()

        # Camera processing
        if start_camera:
            self.process_camera(
                video_placeholder,
                prediction_placeholder,
                sequence_placeholder,
                sentence_placeholder,
            )

    def process_camera(
        self,
        video_placeholder,
        prediction_placeholder,
        sequence_placeholder,
        sentence_placeholder,
    ):
        """Process camera feed."""
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Could not open webcam")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.VIDEO_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.VIDEO_HEIGHT)

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    st.error("Failed to read frame")
                    break

                # Flip for mirror view
                frame = cv2.flip(frame, 1)

                # Process frame
                output_frame, prediction = st.session_state.predictor.process_frame(frame)

                # Process sequence
                new_sign, detected_sign = st.session_state.sequence_recognizer.process_prediction(prediction)

                # Update sequence
                if new_sign:
                    st.session_state.recognized_sequence = st.session_state.sequence_recognizer.get_sequence()

                    # Auto-speak
                    if st.session_state.tts and detected_sign:
                        st.session_state.tts.speak_async(detected_sign.replace('_', ' '))

                # Convert BGR to RGB
                output_frame = cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB)

                # Display video
                video_placeholder.image(output_frame, channels="RGB", use_column_width=True)

                # Update prediction display
                if prediction:
                    prediction_placeholder.markdown(f"""
                    **Sign:** {prediction['label'].replace('_', ' ').upper()}

                    **Confidence:** {prediction['confidence']:.1%}

                    ---
                    """)
                else:
                    prediction_placeholder.info("No sign detected")

                # Update sequence display
                sequence = st.session_state.recognized_sequence
                if sequence:
                    sequence_text = " → ".join([s.replace('_', ' ') for s in sequence[-10:]])
                    sequence_placeholder.markdown(f"**{sequence_text}**")

                    # Update sentence
                    sentence = st.session_state.sentence_builder.build_sentence(sequence)
                    sentence_placeholder.markdown(f"### {sentence}")
                else:
                    sequence_placeholder.info("No signs recognized yet")
                    sentence_placeholder.info("Start signing...")

                # Small delay to prevent overwhelming the UI
                time.sleep(0.03)

        finally:
            cap.release()

    def speak_sequence(self):
        """Speak the current sequence."""
        if st.session_state.tts is None:
            st.warning("TTS is not enabled")
            return

        sequence = st.session_state.recognized_sequence
        if sequence:
            sentence = st.session_state.sentence_builder.build_sentence(sequence)
            st.session_state.tts.speak_async(sentence)
            st.success(f"Speaking: {sentence}")
        else:
            st.info("No sequence to speak")

    def render_about(self):
        """Render the about tab."""
        st.markdown("""
        ## About This System

        This is a **multimodal sign language translator** that uses computer vision and deep learning
        to recognize sign language gestures in real-time.

        ### Features

        - 🎥 **Real-time Recognition**: Process live video from webcam
        - 🤖 **Deep Learning**: CNN-LSTM architecture for accurate gesture recognition
        - 👁️ **Multimodal Detection**: Tracks hands, face, and body pose
        - 🔊 **Text-to-Speech**: Convert recognized signs to audio
        - 📝 **Continuous Recognition**: Recognize sequences of signs
        - 📊 **Performance Metrics**: Real-time FPS and latency monitoring

        ### Technology Stack

        - **Computer Vision**: OpenCV, MediaPipe
        - **Deep Learning**: TensorFlow, Keras
        - **Web Interface**: Streamlit
        - **Text-to-Speech**: pyttsx3, gTTS

        ### Model Architecture

        The system uses a CNN-LSTM hybrid architecture:

        1. **Convolutional layers** extract spatial features from landmark positions
        2. **LSTM layers** capture temporal patterns in gesture sequences
        3. **Dense layers** perform final classification

        ### Supported Signs

        The model can recognize the following signs:
        """)

        # Display signs in columns
        signs = self.settings.SIGNS
        cols = st.columns(4)

        for i, sign in enumerate(signs):
            with cols[i % 4]:
                st.markdown(f"- {sign.replace('_', ' ').title()}")

    def render_settings(self):
        """Render the settings tab."""
        st.subheader("Advanced Settings")

        st.markdown("### Sequence Recognition")

        min_confidence = st.slider(
            "Minimum Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
        )

        min_stable_frames = st.slider(
            "Minimum Stable Frames",
            min_value=5,
            max_value=30,
            value=10,
        )

        cooldown_frames = st.slider(
            "Cooldown Frames",
            min_value=5,
            max_value=30,
            value=15,
        )

        if st.button("Apply Settings"):
            # Update sequence recognizer settings
            st.session_state.sequence_recognizer = SequenceRecognizer(
                min_confidence=min_confidence,
                min_stable_frames=min_stable_frames,
                cooldown_frames=cooldown_frames,
            )
            st.success("Settings applied!")

        st.markdown("### System Information")

        st.info(f"""
        - **Project Root**: {self.settings.PROJECT_ROOT}
        - **Models Directory**: {self.settings.MODELS_DIR}
        - **Data Directory**: {self.settings.DATA_DIR}
        - **Sequence Length**: {self.settings.SEQUENCE_LENGTH} frames
        - **Feature Dimension**: {self.settings.TOTAL_LANDMARKS}
        """)


def main():
    """Main entry point."""
    app = SignLanguageApp()
    app.run()


if __name__ == "__main__":
    main()
