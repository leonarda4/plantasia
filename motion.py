"""Whole-frame movement, gated by person presence. No identity tracking."""
from dataclasses import dataclass, field
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class Person:
    box: tuple
    # A per-person foreground mask in camera coordinates, never a bounding-box fill.
    mask: np.ndarray = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class Reading:
    people: int
    motion: float  # normalized activity score, 0..1 (not physical speed)
    target: float
    level: float
    crowd: float
    people_max: int
    intensity: str
    contributions: tuple = ()
    target_box: tuple = None


class MotionMeter:
    def __init__(self, full_motion=0.12, smoothing=0.6, noise_threshold=8,
                 intensity="motion", people_max=3):
        if not all(math.isfinite(v) and v > 0 for v in (full_motion, smoothing)):
            raise ValueError("Motion sensitivity and smoothing must be positive and finite")
        if not 0 <= noise_threshold < 255:
            raise ValueError("Noise threshold must be between 0 and 254")
        if intensity not in ("motion", "people"):
            raise ValueError("Intensity must use motion or people")
        if not isinstance(people_max, int) or people_max < 1:
            raise ValueError("People maximum must be a positive integer")
        self.intensity = intensity
        self.people_max = people_max
        self.full_motion = full_motion
        self.smoothing = smoothing
        self.noise_threshold = noise_threshold
        self.anchor = None
        self.anchor_time = None
        self.frame_shape = None
        self.last_time = None
        self.motion = 0.0
        self.level = 0.0

    def update(self, frame, people_count, now):
        if not math.isfinite(now) or people_count < 0:
            raise ValueError("Invalid timestamp or people count")
        if self.last_time is not None and now <= self.last_time:
            raise ValueError("Timestamps must increase")
        dt = 0 if self.last_time is None else now - self.last_time
        self.last_time = now
        # Compare original frames, before drawing any labels or overlays.
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        reset = (self.anchor is None or self.frame_shape != frame.shape
                 or now - self.anchor_time > 0.75)
        if reset:
            self.anchor, self.anchor_time = gray, now
            self.frame_shape = frame.shape
            self.motion = self.level = 0.0
        elif now - self.anchor_time >= 0.1 - 1e-9:
            interval = now - self.anchor_time
            delta = gray.astype(np.float32) - self.anchor.astype(np.float32)
            # Suppress uniform auto-exposure changes and small sensor noise.
            delta = np.abs(delta - np.median(delta))
            delta[delta <= self.noise_threshold] = 0
            change_per_second = float(delta.mean()) / 255 / interval
            self.motion = min(1.0, change_per_second / self.full_motion)
            self.anchor, self.anchor_time = gray, now
        crowd = min(1.0, people_count / self.people_max)
        target = (crowd if self.intensity == "people" else self.motion) if people_count else 0.0
        self.level += (target - self.level) * (1 - math.exp(-dt / self.smoothing))
        if not people_count:
            self.level = 0.0
        return Reading(people_count, self.motion, target, self.level,
                       crowd, self.people_max, self.intensity)
