"""
MODULE 1: Webcam Input Capture & Preprocessing
===============================================
Responsibility:
  - Initialize and manage webcam feed
  - Apply preprocessing: flip, resize, convert color spaces
  - Provide a clean, normalized frame ready for hand detection
"""

import cv2
import numpy as np


class WebcamCapture:
    """
    Handles all webcam I/O and frame preprocessing.
    Produces BGR frames (for display) and RGB frames (for MediaPipe).
    """

    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap = None
        self._frame_count = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> bool:
        """Open the webcam. Returns True on success."""
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"[Module 1] ERROR: Cannot open camera index {self.camera_index}")
            return False

        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        print(f"[Module 1] Camera started — {self.width}x{self.height} @ 30 fps")
        return True

    def release(self):
        """Release webcam resource."""
        if self.cap and self.cap.isOpened():
            self.cap.release()
            print("[Module 1] Camera released.")

    # ------------------------------------------------------------------
    # Frame acquisition
    # ------------------------------------------------------------------
    def read_raw(self):
        """Read a raw frame from the webcam. Returns (success, frame)."""
        if self.cap is None or not self.cap.isOpened():
            return False, None
        return self.cap.read()

    # ------------------------------------------------------------------
    # Preprocessing pipeline
    # ------------------------------------------------------------------
    def preprocess(self, frame: np.ndarray):
        """
        Full preprocessing pipeline:
          1. Horizontal flip  (mirror effect — more intuitive for the user)
          2. Resize to target resolution if needed
          3. Produce RGB copy for MediaPipe
          4. Produce grayscale copy for optional background analysis

        Returns:
            bgr_frame  : uint8 BGR  — used for display & drawing
            rgb_frame  : uint8 RGB  — fed into MediaPipe hand detector
            gray_frame : uint8 gray — available for background subtraction
        """
        # 1. Mirror
        frame = cv2.flip(frame, 1)

        # 2. Resize (only if captured size differs from target)
        h, w = frame.shape[:2]
        if w != self.width or h != self.height:
            frame = cv2.resize(frame, (self.width, self.height),
                               interpolation=cv2.INTER_LINEAR)

        bgr_frame = frame

        # 3. RGB copy
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        # 4. Grayscale copy
        gray_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

        self._frame_count += 1
        return bgr_frame, rgb_frame, gray_frame

    # ------------------------------------------------------------------
    # Utility: ROI cropping for hand region
    # ------------------------------------------------------------------
    @staticmethod
    def crop_roi(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                 padding: int = 20) -> np.ndarray:
        """
        Crop a region of interest (hand bounding box) with padding.
        Safe-clips to frame boundaries.
        """
        h, w = frame.shape[:2]
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        return frame[y1:y2, x1:x2]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def is_open(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def get_fps(self) -> float:
        if self.cap:
            return self.cap.get(cv2.CAP_PROP_FPS)
        return 0.0