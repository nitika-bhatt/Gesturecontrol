"""
MODULE 3: Gesture Recognition
==============================
Responsibility:
  - Maintain a database of named gesture definitions
  - Match incoming HandData against the gesture database
  - Apply temporal smoothing (majority vote over N frames) to prevent jitter
  - Return the best-matching gesture name and confidence score
"""

import time
import numpy as np
from collections import deque, Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

# Import HandData from Module 2
from modules.Module2 import HandData


# ──────────────────────────────────────────────────────────────────────────────
# Gesture Definition
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class GestureDefinition:
    """
    A gesture is defined by a rule function that evaluates a HandData object.
    The rule returns a confidence in [0.0, 1.0]; values >= threshold match.
    """
    name: str
    description: str
    icon: str                                   # single emoji for UI
    rule: Callable[[HandData], float]           # returns confidence 0-1
    threshold: float = 0.90
    priority: int = 0                           # higher = checked first


# ──────────────────────────────────────────────────────────────────────────────
# Built-in Gesture Database
# ──────────────────────────────────────────────────────────────────────────────

def _fingers(hand: HandData, pattern: List[int]) -> float:
    """Helper: compare finger states to expected pattern, return fraction matching."""
    matches = sum(a == b for a, b in zip(hand.finger_states, pattern))
    return matches / 5.0


def _build_gesture_db() -> List[GestureDefinition]:
    """
    Returns the gesture database — a list of GestureDefinition objects.
    finger_states order: [thumb, index, middle, ring, pinky]
                          1=extended, 0=folded
    """
    gestures = [
        # ── VOLUME / BRIGHTNESS ─────────────────────────────────────────────
        GestureDefinition(
            name="VOLUME_UP",
            description="Thumbs Up",
            icon="👍",
            priority=10,
            rule=lambda h: (
                1.0 if (h.finger_states == [1,0,0,0,0] and
                        h.landmarks[4].y < h.landmarks[3].y)
                else 0.0
            )
        ),
        GestureDefinition(
            name="VOLUME_DOWN",
            description="Thumbs Down",
            icon="👎",
            priority=10,
            rule=lambda h: (
                1.0 if (h.finger_states == [1,0,0,0,0] and
                        h.landmarks[4].y > h.landmarks[3].y and
                        h.landmarks[4].y > h.landmarks[0].y)
                else 0.0
            )
        ),

        # ── MEDIA CONTROL ───────────────────────────────────────────────────
        GestureDefinition(
            name="PLAY_PAUSE",
            description="Open Palm (all 5 fingers extended)",
            icon="✋",
            priority=5,
            rule=lambda h: (
                1.0 if h.finger_states == [1,1,1,1,1] else 0.0
            )
        ),
        GestureDefinition(
            name="STOP",
            description="Closed Fist",
            icon="✊",
            priority=5,
            rule=lambda h: (
                1.0 if h.finger_states == [0,0,0,0,0] else 0.0
            )
        ),
        GestureDefinition(
            name="NEXT_TRACK",
            description="Index finger pointing right",
            icon="☞",
            priority=8,
            rule=lambda h: (
                1.0 if (h.finger_states == [0,1,0,0,0] and
                        h.landmarks[8].x > h.landmarks[5].x + 0.05)
                else 0.0
            )
        ),
        GestureDefinition(
            name="PREV_TRACK",
            description="Index finger pointing left",
            icon="☜",
            priority=8,
            rule=lambda h: (
                1.0 if (h.finger_states == [0,1,0,0,0] and
                        h.landmarks[8].x < h.landmarks[5].x - 0.05)
                else 0.0
            )
        ),

        # ── SCROLL / NAVIGATION ─────────────────────────────────────────────
        GestureDefinition(
            name="SCROLL_UP",
            description="Two fingers up (index + middle)",
            icon="✌️",
            priority=7,
            rule=lambda h: (
                1.0 if (h.finger_states == [0,1,1,0,0] and
                        h.landmarks[8].y < h.landmarks[5].y - 0.04)
                else 0.0
            )
        ),
        GestureDefinition(
            name="SCROLL_DOWN",
            description="Two fingers pointing down",
            icon="🖕",   # pointing-down stand-in
            priority=7,
            rule=lambda h: (
                1.0 if (h.finger_states == [0,1,1,0,0] and
                        h.landmarks[8].y > h.landmarks[5].y + 0.04)
                else 0.0
            )
        ),

        # ── ZOOM ────────────────────────────────────────────────────────────
        GestureDefinition(
            name="ZOOM_IN",
            description="Pinch open (thumb + index spread wide)",
            icon="🔍+",
            priority=9,
            rule=lambda h: (
                1.0 if (h.finger_states[0] == 1 and h.finger_states[1] == 1 and
                        h.finger_states[2:] == [0,0,0] and
                        h.pinch_distance > 0.18)
                else 0.0
            )
        ),
        GestureDefinition(
            name="ZOOM_OUT",
            description="Pinch close (thumb + index tips nearly touching)",
            icon="🔍-",
            priority=9,
            rule=lambda h: (
                1.0 if (h.finger_states[0] == 1 and h.finger_states[1] == 1 and
                        h.finger_states[2:] == [0,0,0] and
                        h.pinch_distance < 0.06)
                else 0.0
            )
        ),

        # ── SCREENSHOT / SPECIAL ────────────────────────────────────────────
        GestureDefinition(
            name="SCREENSHOT",
            description="Spider-Man hand (index + pinky extended)",
            icon="🤙",
            priority=9,
            rule=lambda h: (
                1.0 if h.finger_states == [0,1,0,0,1] else 0.0
            )
        ),
        GestureDefinition(
            name="LOCK_SCREEN",
            description="Rock-on sign (index + pinky + thumb extended)",
            icon="🤘",
            priority=9,
            rule=lambda h: (
                1.0 if h.finger_states == [1,1,0,0,1] else 0.0
            )
        ),

        # ── MOUSE CONTROL ───────────────────────────────────────────────────
        GestureDefinition(
            name="MOUSE_MOVE",
            description="Index finger only — move cursor",
            icon="☝️",
            priority=6,
            rule=lambda h: (
                1.0 if (h.finger_states == [0,1,0,0,0] and
                        abs(h.landmarks[8].x - h.landmarks[5].x) <= 0.05)
                else 0.0
            )
        ),
        GestureDefinition(
            name="LEFT_CLICK",
            description="Pinch gesture (thumb+index touch)",
            icon="👌",
            priority=11,
            rule=lambda h: (
                1.0 if (h.pinch_distance < 0.04 and
                        h.finger_states[2:] == [0,0,0])
                else 0.0
            )
        ),

        # ── BRIGHTNESS ──────────────────────────────────────────────────────
        GestureDefinition(
            name="BRIGHTNESS_UP",
            description="Three fingers up (index+middle+ring)",
            icon="🌟",
            priority=7,
            rule=lambda h: (
                1.0 if h.finger_states == [0,1,1,1,0] else 0.0
            )
        ),
        GestureDefinition(
            name="BRIGHTNESS_DOWN",
            description="Ring + pinky extended only",
            icon="🌑",
            priority=7,
            rule=lambda h: (
                1.0 if h.finger_states == [0,0,0,1,1] else 0.0
            )
        ),
    ]

    return sorted(gestures, key=lambda g: g.priority, reverse=True)


# ──────────────────────────────────────────────────────────────────────────────
# Recognition engine
# ──────────────────────────────────────────────────────────────────────────────

class GestureRecognizer:
    """
    Matches HandData against the gesture DB.
    Uses a temporal majority-vote buffer to smooth flickering.
    """

    NO_GESTURE = "NONE"

    def __init__(self, smoothing_window: int = 7):
        self.gesture_db: List[GestureDefinition] = _build_gesture_db()
        self._history: deque = deque(maxlen=smoothing_window)
        self._last_gesture: str = self.NO_GESTURE
        self._last_gesture_time: float = 0.0
        print(f"[Module 3] GestureRecognizer ready — "
              f"{len(self.gesture_db)} gestures in DB, "
              f"smoothing_window={smoothing_window}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def recognize(self, hand: Optional[HandData]) -> Tuple[str, float]:
        """
        Identify the gesture in the current frame.
        Returns (gesture_name, confidence) after temporal smoothing.
        """
        if hand is None:
            self._history.append(self.NO_GESTURE)
            return self._smoothed(), 0.0

        raw, conf = self._match(hand)
        self._history.append(raw)
        smoothed = self._smoothed()
        self._last_gesture = smoothed
        return smoothed, conf

    def get_gesture_list(self) -> List[Dict]:
        """Return the gesture DB as a list of dicts for display."""
        return [
            {"name": g.name, "description": g.description, "icon": g.icon}
            for g in self.gesture_db
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _match(self, hand: HandData) -> Tuple[str, float]:
        """Try every gesture rule in priority order; return first that fires."""
        for gesture in self.gesture_db:
            conf = gesture.rule(hand)
            if conf >= gesture.threshold:
                return gesture.name, conf
        return self.NO_GESTURE, 0.0

    def _smoothed(self) -> str:
        """Return the most common gesture in the history buffer."""
        if not self._history:
            return self.NO_GESTURE
        most_common, _ = Counter(self._history).most_common(1)[0]
        return most_common