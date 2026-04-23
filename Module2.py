"""
MODULE 2: Gesture Interception (Hand Detection & Landmark Extraction)
======================================================================
Responsibility:
  - Detect hands in each preprocessed RGB frame (via MediaPipe Hands)
  - Extract 21 3-D landmarks per hand
  - Compute derived features: finger states, angles, distances
  - Package everything into a structured HandData object
"""

import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Landmark:
    x: float   # normalised [0-1]
    y: float
    z: float

    def pixel(self, width: int, height: int) -> Tuple[int, int]:
        """Convert normalised coords to pixel coords."""
        return int(self.x * width), int(self.y * height)


@dataclass
class HandData:
    """All extracted information about one detected hand."""
    landmarks: List[Landmark]          # 21 landmarks
    handedness: str                    # 'Left' or 'Right'
    finger_states: List[int]           # 1=extended, 0=folded  [thumb, index, middle, ring, pinky]
    extended_count: int                # number of extended fingers
    bounding_box: Tuple[int,int,int,int]  # (x1,y1,x2,y2) in pixels
    wrist_px: Tuple[int,int]           # wrist pixel location
    index_tip_px: Tuple[int,int]       # index-finger tip pixel
    thumb_tip_px: Tuple[int,int]       # thumb tip pixel
    pinch_distance: float              # thumb-index tip distance (normalised)
    raw_confidence: float              # detection confidence


# ──────────────────────────────────────────────────────────────────────────────
# Detector class
# ──────────────────────────────────────────────────────────────────────────────

class HandDetector:
    """
    Wraps MediaPipe Hands for multi-hand landmark detection.
    Outputs rich HandData objects consumed by Module 3.
    """

    # MediaPipe landmark indices
    WRIST       = 0
    THUMB_CMC   = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
    INDEX_MCP   = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
    MIDDLE_MCP  = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
    RING_MCP    = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
    PINKY_MCP   = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20

    # Finger tip and MCP indices for extension check
    FINGER_TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    FINGER_MCPS = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
    FINGER_PIPS = [THUMB_IP,  INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]

    def __init__(self,
                 max_hands: int = 1,
                 detection_confidence: float = 0.7,
                 tracking_confidence: float = 0.6):
        self.mp_hands = mp.solutions.hands
        self.mp_draw  = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        print(f"[Module 2] HandDetector ready — max_hands={max_hands}")

    # ------------------------------------------------------------------
    # Main processing entry point
    # ------------------------------------------------------------------
    def process_frame(self, rgb_frame: np.ndarray) -> List[HandData]:
        """
        Run MediaPipe on an RGB frame.
        Returns a list of HandData (one per detected hand).
        """
        h, w = rgb_frame.shape[:2]
        results = self.hands.process(rgb_frame)

        detected: List[HandData] = []
        if not results.multi_hand_landmarks:
            return detected

        for hand_lms, hand_info in zip(
                results.multi_hand_landmarks,
                results.multi_handedness):

            # --- Raw landmarks ---
            landmarks = [
                Landmark(lm.x, lm.y, lm.z)
                for lm in hand_lms.landmark
            ]

            # --- Handedness ---
            handedness = hand_info.classification[0].label   # 'Left' / 'Right'
            confidence = hand_info.classification[0].score

            # --- Bounding box ---
            xs = [lm.x * w for lm in hand_lms.landmark]
            ys = [lm.y * h for lm in hand_lms.landmark]
            x1, x2 = int(min(xs)), int(max(xs))
            y1, y2 = int(min(ys)), int(max(ys))

            # --- Key pixel positions ---
            wrist_px      = landmarks[self.WRIST].pixel(w, h)
            index_tip_px  = landmarks[self.INDEX_TIP].pixel(w, h)
            thumb_tip_px  = landmarks[self.THUMB_TIP].pixel(w, h)

            # --- Finger extension states ---
            finger_states = self._compute_finger_states(landmarks, handedness)
            extended_count = sum(finger_states)

            # --- Pinch distance ---
            pinch_distance = self._distance(
                landmarks[self.THUMB_TIP],
                landmarks[self.INDEX_TIP]
            )

            detected.append(HandData(
                landmarks=landmarks,
                handedness=handedness,
                finger_states=finger_states,
                extended_count=extended_count,
                bounding_box=(x1, y1, x2, y2),
                wrist_px=wrist_px,
                index_tip_px=index_tip_px,
                thumb_tip_px=thumb_tip_px,
                pinch_distance=pinch_distance,
                raw_confidence=confidence
            ))

        return detected

    # ------------------------------------------------------------------
    # Feature computation helpers
    # ------------------------------------------------------------------
    def _compute_finger_states(self, lms: List[Landmark],
                                handedness: str) -> List[int]:
        """
        Return [thumb, index, middle, ring, pinky] — 1=extended, 0=folded.
        Thumb uses horizontal comparison (left/right flip aware).
        Other fingers use vertical comparison (tip y < pip y → extended).
        """
        states = []

        # Thumb (horizontal)
        tip = lms[self.THUMB_TIP]
        mcp = lms[self.THUMB_MCP]
        if handedness == 'Right':
            states.append(1 if tip.x < mcp.x else 0)
        else:
            states.append(1 if tip.x > mcp.x else 0)

        # Index → Pinky (vertical)
        for tip_idx, pip_idx in zip(
                [self.INDEX_TIP, self.MIDDLE_TIP, self.RING_TIP, self.PINKY_TIP],
                [self.INDEX_PIP, self.MIDDLE_PIP, self.RING_PIP, self.PINKY_PIP]):
            states.append(1 if lms[tip_idx].y < lms[pip_idx].y else 0)

        return states   # length 5

    @staticmethod
    def _distance(a: Landmark, b: Landmark) -> float:
        """Euclidean distance between two normalised landmarks."""
        return np.hypot(a.x - b.x, a.y - b.y)

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------
    def draw_landmarks(self, bgr_frame: np.ndarray,
                       rgb_results) -> np.ndarray:
        """Draw MediaPipe skeleton directly from raw results (for debug view)."""
        # We pass raw mp results here for drawing
        # Caller must pass results.multi_hand_landmarks
        if rgb_results is None:
            return bgr_frame
        for hand_lms in rgb_results:
            self.mp_draw.draw_landmarks(
                bgr_frame, hand_lms, self.mp_hands.HAND_CONNECTIONS,
                self.mp_styles.get_default_hand_landmarks_style(),
                self.mp_styles.get_default_hand_connections_style()
            )
        return bgr_frame

    def draw_hand_data(self, frame: np.ndarray,
                       hand: HandData) -> np.ndarray:
        """Draw bounding box, wrist dot, and finger states on frame."""
        x1, y1, x2, y2 = hand.bounding_box
        h, w = frame.shape[:2]

        # Bounding box
        cv2.rectangle(frame, (x1-10, y1-10), (x2+10, y2+10),
                      (0, 255, 100), 2)

        # Wrist label
        cv2.circle(frame, hand.wrist_px, 6, (255, 200, 0), -1)

        # Finger state bar
        finger_names = ['T', 'I', 'M', 'R', 'P']
        for i, (name, state) in enumerate(zip(finger_names, hand.finger_states)):
            colour = (0, 255, 80) if state else (0, 60, 220)
            cx = x1 + i * 22
            cv2.rectangle(frame, (cx, y2+14), (cx+18, y2+34), colour, -1)
            cv2.putText(frame, name, (cx+3, y2+30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

        return frame

    def close(self):
        self.hands.close()