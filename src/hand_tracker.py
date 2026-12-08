"""Fast local MediaPipe Hands tracker with stability detection for auto-snapshotting."""

from __future__ import annotations
from dataclasses import dataclass
import math
import time
import cv2
import mediapipe as mp
import numpy as np


@dataclass
class HandInfo:
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    landmarks_px: list[tuple[int, int]]


@dataclass
class HandFrameState:
    hands: list[HandInfo]
    steady_progress: float  # 0..1 progress toward auto-snapshot
    should_auto_scan: bool


class HandStabilityTracker:
    """Tracks hands at 30+ FPS locally and triggers an auto-snapshot when held steady."""

    def __init__(self, hold_seconds: float = 1.15, cooldown_seconds: float = 3.5) -> None:
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds
        self.auto_scan = True

        self.mp_hands = mp.solutions.hands
        self.hand_connections = list(self.mp_hands.HAND_CONNECTIONS)
        self.tracker = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.5,
        )

        self._anchor_center: tuple[float, float] | None = None
        self._steady_since: float = 0.0
        self._last_scan_time: float = 0.0
        self._waiting_for_change: bool = False

    def process(self, frame_bgr: np.ndarray, scanner_busy: bool) -> HandFrameState:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.tracker.process(rgb)

        hands: list[HandInfo] = []
        if res.multi_hand_landmarks:
            for lm_list in res.multi_hand_landmarks:
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in lm_list.landmark]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                cx = sum(xs) / len(xs)
                cy = sum(ys) / len(ys)
                hands.append(HandInfo(bbox=(min(xs), min(ys), max(xs), max(ys)), center=(cx, cy), landmarks_px=pts))

        now = time.monotonic()
        if not hands:
            self._anchor_center = None
            self._waiting_for_change = False
            return HandFrameState(hands=[], steady_progress=0.0, should_auto_scan=False)

        # Average center across visible hand(s)
        cx = sum(hand.center[0] for hand in hands) / len(hands)
        cy = sum(hand.center[1] for hand in hands) / len(hands)

        if self._anchor_center is None:
            self._anchor_center = (cx, cy)
            self._steady_since = now
            return HandFrameState(hands=hands, steady_progress=0.0, should_auto_scan=False)

        dist = math.hypot(cx - self._anchor_center[0], cy - self._anchor_center[1])
        move_thresh = max(36.0, w * 0.055)

        if dist > move_thresh:
            # Hand moved significantly -> reset stability timer & allow next auto-scan
            self._anchor_center = (cx, cy)
            self._steady_since = now
            self._waiting_for_change = False
            return HandFrameState(hands=hands, steady_progress=0.0, should_auto_scan=False)

        if not self.auto_scan or scanner_busy or self._waiting_for_change:
            return HandFrameState(hands=hands, steady_progress=0.0, should_auto_scan=False)

        if (now - self._last_scan_time) < self.cooldown_seconds:
            return HandFrameState(hands=hands, steady_progress=0.0, should_auto_scan=False)

        elapsed = now - self._steady_since
        progress = min(1.0, elapsed / max(0.2, self.hold_seconds))
        if elapsed >= self.hold_seconds:
            self._last_scan_time = now
            self._waiting_for_change = True
            return HandFrameState(hands=hands, steady_progress=1.0, should_auto_scan=True)

        return HandFrameState(hands=hands, steady_progress=progress, should_auto_scan=False)

    def notify_manual_scan(self) -> None:
        self._last_scan_time = time.monotonic()
        self._waiting_for_change = True

    def close(self) -> None:
        self.tracker.close()
