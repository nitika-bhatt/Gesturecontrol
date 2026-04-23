"""
MODULE 4: Command Execution
============================
Responsibility:
  - Map recognized gesture names to concrete system operations
  - Apply cooldown/debounce so commands don't repeat too fast
  - Execute actions: volume, brightness, media, mouse, screenshot, etc.
  - Log a history of executed commands
  - Works cross-platform (Linux/Windows/macOS) with graceful fallbacks
"""

import os
import sys
import time
import platform
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# Command record
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CommandRecord:
    gesture: str
    action: str
    timestamp: float
    success: bool
    detail: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# Platform detector
# ──────────────────────────────────────────────────────────────────────────────

PLATFORM = platform.system()   # 'Linux', 'Windows', 'Darwin'


# ──────────────────────────────────────────────────────────────────────────────
# Low-level system helpers
# ──────────────────────────────────────────────────────────────────────────────

class SystemActions:
    """
    Platform-aware implementations of each system action.
    Every method returns (success: bool, detail: str).
    """

    # ── Volume ────────────────────────────────────────────────────────────────
    @staticmethod
    def volume_up() -> Tuple[bool, str]:
        return SystemActions._volume_change(+10)

    @staticmethod
    def volume_down() -> Tuple[bool, str]:
        return SystemActions._volume_change(-10)

    @staticmethod
    def _volume_change(delta: int) -> Tuple[bool, str]:
        direction = "up" if delta > 0 else "down"
        try:
            if PLATFORM == "Linux":
                subprocess.run(
                    ["amixer", "-q", "sset", "Master",
                     f"{abs(delta)}%{'+'if delta>0 else '-'}"],
                    check=True, capture_output=True
                )
            elif PLATFORM == "Darwin":
                # macOS — use osascript
                code = f"set volume output volume (output volume of (get volume settings) {'+' if delta>0 else '-'} {abs(delta)})"
                subprocess.run(["osascript", "-e", code], check=True, capture_output=True)
            elif PLATFORM == "Windows":
                # Windows — use nircmd if available, else log only
                cmd = "nircmd.exe changesysvolume " + str(delta * 655)
                subprocess.run(cmd, shell=True, check=True, capture_output=True)
            return True, f"Volume {direction} {abs(delta)}%"
        except Exception as e:
            return False, f"Volume {direction} failed: {e}"

    # ── Brightness ────────────────────────────────────────────────────────────
    @staticmethod
    def brightness_up() -> Tuple[bool, str]:
        return SystemActions._brightness_change(+10)

    @staticmethod
    def brightness_down() -> Tuple[bool, str]:
        return SystemActions._brightness_change(-10)

    @staticmethod
    def _brightness_change(delta: int) -> Tuple[bool, str]:
        direction = "up" if delta > 0 else "down"
        try:
            if PLATFORM == "Linux":
                # Try xrandr
                result = subprocess.run(
                    ["xrandr", "--listmonitors"],
                    capture_output=True, text=True
                )
                monitors = [l.split()[-1] for l in result.stdout.split('\n')
                            if '+' in l and l.strip()]
                for mon in monitors[:1]:
                    subprocess.run(
                        ["xrandr", "--output", mon,
                         "--brightness",
                         str(max(0.1, min(1.0, 0.7 + delta/100)))],
                        capture_output=True
                    )
            elif PLATFORM == "Darwin":
                pass  # brightness control on macOS needs IOKit
            return True, f"Brightness {direction} {abs(delta)}%"
        except Exception as e:
            return False, f"Brightness change failed: {e}"

    # ── Media ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _send_xdotool_key(key: str) -> Tuple[bool, str]:
        try:
            if PLATFORM == "Linux":
                subprocess.run(["xdotool", "key", key],
                               capture_output=True, check=True)
            elif PLATFORM == "Darwin":
                subprocess.run(
                    ["osascript", "-e",
                     f'tell application "System Events" to key code {key}'],
                    capture_output=True
                )
            return True, f"Key sent: {key}"
        except Exception as e:
            return False, str(e)

    @staticmethod
    def play_pause() -> Tuple[bool, str]:
        return SystemActions._send_xdotool_key("XF86AudioPlay")

    @staticmethod
    def next_track() -> Tuple[bool, str]:
        return SystemActions._send_xdotool_key("XF86AudioNext")

    @staticmethod
    def prev_track() -> Tuple[bool, str]:
        return SystemActions._send_xdotool_key("XF86AudioPrev")

    @staticmethod
    def stop() -> Tuple[bool, str]:
        return SystemActions._send_xdotool_key("XF86AudioStop")

    # ── Scroll ────────────────────────────────────────────────────────────────
    @staticmethod
    def scroll_up() -> Tuple[bool, str]:
        try:
            if PLATFORM == "Linux":
                subprocess.run(["xdotool", "click", "4"], capture_output=True)
            return True, "Scroll up"
        except Exception as e:
            return False, str(e)

    @staticmethod
    def scroll_down() -> Tuple[bool, str]:
        try:
            if PLATFORM == "Linux":
                subprocess.run(["xdotool", "click", "5"], capture_output=True)
            return True, "Scroll down"
        except Exception as e:
            return False, str(e)

    # ── Zoom ──────────────────────────────────────────────────────────────────
    @staticmethod
    def zoom_in() -> Tuple[bool, str]:
        try:
            if PLATFORM == "Linux":
                subprocess.run(["xdotool", "key", "ctrl+plus"], capture_output=True)
            return True, "Zoom in"
        except Exception as e:
            return False, str(e)

    @staticmethod
    def zoom_out() -> Tuple[bool, str]:
        try:
            if PLATFORM == "Linux":
                subprocess.run(["xdotool", "key", "ctrl+minus"], capture_output=True)
            return True, "Zoom out"
        except Exception as e:
            return False, str(e)

    # ── Mouse ─────────────────────────────────────────────────────────────────
    @staticmethod
    def move_mouse(x: int, y: int, screen_w: int, screen_h: int) -> Tuple[bool, str]:
        try:
            if PLATFORM == "Linux":
                subprocess.run(
                    ["xdotool", "mousemove", str(x), str(y)],
                    capture_output=True
                )
            return True, f"Mouse → ({x},{y})"
        except Exception as e:
            return False, str(e)

    @staticmethod
    def left_click() -> Tuple[bool, str]:
        try:
            if PLATFORM == "Linux":
                subprocess.run(["xdotool", "click", "1"], capture_output=True)
            return True, "Left click"
        except Exception as e:
            return False, str(e)

    # ── System ────────────────────────────────────────────────────────────────
    @staticmethod
    def screenshot() -> Tuple[bool, str]:
        try:
            fname = f"screenshot_{int(time.time())}.png"
            if PLATFORM == "Linux":
                subprocess.run(["scrot", fname], capture_output=True)
            elif PLATFORM == "Darwin":
                subprocess.run(["screencapture", fname], capture_output=True)
            elif PLATFORM == "Windows":
                subprocess.run(["snippingtool", "/clip"], capture_output=True)
            return True, f"Screenshot → {fname}"
        except Exception as e:
            return False, str(e)

    @staticmethod
    def lock_screen() -> Tuple[bool, str]:
        try:
            if PLATFORM == "Linux":
                subprocess.run(["xdg-screensaver", "lock"], capture_output=True)
            elif PLATFORM == "Darwin":
                subprocess.run(["/System/Library/CoreServices/Menu Extras/User.menu/"
                                "Contents/Resources/CGSession", "-suspend"], capture_output=True)
            return True, "Screen locked"
        except Exception as e:
            return False, str(e)


# ──────────────────────────────────────────────────────────────────────────────
# Command Executor
# ──────────────────────────────────────────────────────────────────────────────

class CommandExecutor:
    """
    Receives a gesture name → executes the mapped system command.
    Applies per-gesture cooldowns and logs history.
    """

    DEFAULT_COOLDOWN = 1.2   # seconds between repeated executions of same gesture
    MOUSE_COOLDOWN   = 0.04  # mouse move is rapid

    def __init__(self, log_size: int = 50):
        self._history: deque = deque(maxlen=log_size)
        self._last_exec: Dict[str, float] = {}  # gesture → last exec timestamp
        self._gesture_map: Dict[str, Callable] = self._build_map()
        self._cooldowns: Dict[str, float] = {
            "MOUSE_MOVE":     self.MOUSE_COOLDOWN,
            "SCROLL_UP":      0.15,
            "SCROLL_DOWN":    0.15,
            "VOLUME_UP":      0.3,
            "VOLUME_DOWN":    0.3,
        }
        print(f"[Module 4] CommandExecutor ready — "
              f"{len(self._gesture_map)} gesture→action mappings")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def execute(self, gesture: str,
                hand_data=None,
                frame_w: int = 1280,
                frame_h: int = 720) -> Optional[CommandRecord]:
        """
        Execute the command for `gesture`, if cooldown has elapsed.
        Returns a CommandRecord or None (if cooldown not elapsed / no gesture).
        """
        if gesture == "NONE" or gesture not in self._gesture_map:
            return None

        now = time.time()
        cooldown = self._cooldowns.get(gesture, self.DEFAULT_COOLDOWN)
        last = self._last_exec.get(gesture, 0.0)
        if now - last < cooldown:
            return None

        self._last_exec[gesture] = now

        # Special case: mouse move needs coordinates
        if gesture == "MOUSE_MOVE" and hand_data is not None:
            ix, iy = hand_data.index_tip_px
            screen_w, screen_h = self._get_screen_size()
            sx = int(np.interp(ix, [0, frame_w], [0, screen_w]))
            sy = int(np.interp(iy, [0, frame_h], [0, screen_h]))
            ok, detail = SystemActions.move_mouse(sx, sy, screen_w, screen_h)
        else:
            fn = self._gesture_map[gesture]
            ok, detail = fn()

        record = CommandRecord(
            gesture=gesture,
            action=self._action_label(gesture),
            timestamp=now,
            success=ok,
            detail=detail
        )
        self._history.appendleft(record)
        return record

    @property
    def history(self) -> List[CommandRecord]:
        return list(self._history)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _build_map(self) -> Dict[str, Callable]:
        return {
            "VOLUME_UP":      SystemActions.volume_up,
            "VOLUME_DOWN":    SystemActions.volume_down,
            "PLAY_PAUSE":     SystemActions.play_pause,
            "STOP":           SystemActions.stop,
            "NEXT_TRACK":     SystemActions.next_track,
            "PREV_TRACK":     SystemActions.prev_track,
            "SCROLL_UP":      SystemActions.scroll_up,
            "SCROLL_DOWN":    SystemActions.scroll_down,
            "ZOOM_IN":        SystemActions.zoom_in,
            "ZOOM_OUT":       SystemActions.zoom_out,
            "SCREENSHOT":     SystemActions.screenshot,
            "LOCK_SCREEN":    SystemActions.lock_screen,
            "MOUSE_MOVE":     lambda: (True, "mouse move"),
            "LEFT_CLICK":     SystemActions.left_click,
            "BRIGHTNESS_UP":  SystemActions.brightness_up,
            "BRIGHTNESS_DOWN":SystemActions.brightness_down,
        }

    @staticmethod
    def _action_label(gesture: str) -> str:
        labels = {
            "VOLUME_UP":      "Volume ▲",
            "VOLUME_DOWN":    "Volume ▼",
            "PLAY_PAUSE":     "▶/⏸ Play/Pause",
            "STOP":           "⏹ Stop",
            "NEXT_TRACK":     "⏭ Next Track",
            "PREV_TRACK":     "⏮ Prev Track",
            "SCROLL_UP":      "⬆ Scroll Up",
            "SCROLL_DOWN":    "⬇ Scroll Down",
            "ZOOM_IN":        "🔍 Zoom In",
            "ZOOM_OUT":       "🔍 Zoom Out",
            "SCREENSHOT":     "📸 Screenshot",
            "LOCK_SCREEN":    "🔒 Lock Screen",
            "MOUSE_MOVE":     "🖱 Mouse Move",
            "LEFT_CLICK":     "🖱 Left Click",
            "BRIGHTNESS_UP":  "☀ Brightness ▲",
            "BRIGHTNESS_DOWN":"☀ Brightness ▼",
        }
        return labels.get(gesture, gesture)

    @staticmethod
    def _get_screen_size() -> Tuple[int, int]:
        try:
            import subprocess
            out = subprocess.check_output(
                "xdpyinfo | grep dimensions", shell=True, text=True
            )
            parts = out.split()[1].split("x")
            return int(parts[0]), int(parts[1])
        except Exception:
            return 1920, 1080


# Lazy numpy import for interp
try:
    import numpy as np
except ImportError:
    class _np:
        @staticmethod
        def interp(x, src, dst):
            ratio = (x - src[0]) / (src[1] - src[0])
            return dst[0] + ratio * (dst[1] - dst[0])
    np = _np()