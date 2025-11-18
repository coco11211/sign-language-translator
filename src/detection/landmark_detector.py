"""MediaPipe-based landmark detection for hands, pose, and face."""

from dataclasses import dataclass
from typing import Optional, Tuple, List
import cv2
import mediapipe as mp
import numpy as np

from ..config.settings import get_settings
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class DetectionResult:
    """Container for detection results."""

    left_hand: Optional[np.ndarray] = None
    right_hand: Optional[np.ndarray] = None
    pose: Optional[np.ndarray] = None
    face: Optional[np.ndarray] = None
    frame: Optional[np.ndarray] = None

    def has_detections(self) -> bool:
        """Check if any landmarks were detected."""
        return any([
            self.left_hand is not None,
            self.right_hand is not None,
            self.pose is not None,
            self.face is not None,
        ])


class LandmarkDetector:
    """Detect and track hand, pose, and face landmarks using MediaPipe."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        draw_landmarks: bool = True,
    ):
        """
        Initialize the landmark detector.

        Args:
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
            draw_landmarks: Whether to draw landmarks on frames
        """
        self.settings = get_settings()
        self.draw_landmarks = draw_landmarks

        # Initialize MediaPipe components
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # Initialize detectors
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        logger.info("LandmarkDetector initialized")

    def process_frame(self, frame: np.ndarray) -> DetectionResult:
        """
        Process a single frame and detect all landmarks.

        Args:
            frame: Input frame (BGR format from OpenCV)

        Returns:
            DetectionResult containing detected landmarks
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create a copy for drawing
        output_frame = frame.copy() if self.draw_landmarks else frame

        # Process hands
        hands_results = self.hands.process(rgb_frame)
        left_hand, right_hand = self._extract_hands(hands_results)

        if self.draw_landmarks and hands_results.multi_hand_landmarks:
            for hand_landmarks in hands_results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    output_frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style(),
                )

        # Process pose
        pose_results = self.pose.process(rgb_frame)
        pose_landmarks = self._extract_pose(pose_results)

        if self.draw_landmarks and pose_results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                output_frame,
                pose_results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style(),
            )

        # Process face
        face_results = self.face_mesh.process(rgb_frame)
        face_landmarks = self._extract_face(face_results)

        if self.draw_landmarks and face_results.multi_face_landmarks:
            for face_landmarks_obj in face_results.multi_face_landmarks:
                self.mp_drawing.draw_landmarks(
                    output_frame,
                    face_landmarks_obj,
                    self.mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style(),
                )

        return DetectionResult(
            left_hand=left_hand,
            right_hand=right_hand,
            pose=pose_landmarks,
            face=face_landmarks,
            frame=output_frame,
        )

    def _extract_hands(self, results) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract left and right hand landmarks.

        Args:
            results: MediaPipe hands results

        Returns:
            Tuple of (left_hand, right_hand) landmarks or None
        """
        left_hand = None
        right_hand = None

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                # Extract landmarks as numpy array (21 landmarks * 3 coordinates)
                landmarks = np.array([
                    [lm.x, lm.y, lm.z]
                    for lm in hand_landmarks.landmark
                ]).flatten()

                # Determine which hand
                hand_label = handedness.classification[0].label
                if hand_label == "Left":
                    left_hand = landmarks
                else:
                    right_hand = landmarks

        return left_hand, right_hand

    def _extract_pose(self, results) -> Optional[np.ndarray]:
        """
        Extract pose landmarks.

        Args:
            results: MediaPipe pose results

        Returns:
            Pose landmarks array or None
        """
        if results.pose_landmarks:
            return np.array([
                [lm.x, lm.y, lm.z]
                for lm in results.pose_landmarks.landmark
            ]).flatten()
        return None

    def _extract_face(self, results) -> Optional[np.ndarray]:
        """
        Extract face mesh landmarks.

        Args:
            results: MediaPipe face mesh results

        Returns:
            Face landmarks array or None
        """
        if results.multi_face_landmarks:
            # Use only the first face
            face = results.multi_face_landmarks[0]
            return np.array([
                [lm.x, lm.y, lm.z]
                for lm in face.landmark
            ]).flatten()
        return None

    def visualize_landmarks(
        self,
        frame: np.ndarray,
        result: DetectionResult,
        show_info: bool = True,
    ) -> np.ndarray:
        """
        Add visualization overlays to the frame.

        Args:
            frame: Input frame
            result: Detection result
            show_info: Whether to show detection info text

        Returns:
            Frame with overlays
        """
        output = frame.copy()

        if show_info:
            # Add detection status
            y_offset = 30
            status_texts = [
                f"Left Hand: {'✓' if result.left_hand is not None else '✗'}",
                f"Right Hand: {'✓' if result.right_hand is not None else '✗'}",
                f"Pose: {'✓' if result.pose is not None else '✗'}",
                f"Face: {'✓' if result.face is not None else '✗'}",
            ]

            for i, text in enumerate(status_texts):
                color = (0, 255, 0) if '✓' in text else (0, 0, 255)
                cv2.putText(
                    output,
                    text,
                    (10, y_offset + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

        return output

    def release(self):
        """Release MediaPipe resources."""
        self.hands.close()
        self.pose.close()
        self.face_mesh.close()
        logger.info("LandmarkDetector resources released")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
