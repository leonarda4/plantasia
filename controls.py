"""Preview coordinates, object selection and live frequency control."""
from dataclasses import dataclass
import math

import cv2

from proximity import TargetBox

MIN_HZ, MAX_HZ = 20, 20000
PANEL_WIDTH, PANEL_HEIGHT = 1280, 800
PREVIEW_WIDTH, PREVIEW_HEIGHT, PREVIEW_TOP = 960, 540, 124
SLIDER_LEFT, SLIDER_RIGHT, SLIDER_Y = 230, 960, 744


@dataclass(frozen=True)
class Layout:
    """Responsive geometry in logical points, rasterized at the window's DPI."""
    width: int = PANEL_WIDTH
    height: int = PANEL_HEIGHT
    density: float = 1.0
    trains: bool = False

    @property
    def scale(self):
        # Very small windows retain the same reflow with proportionally smaller controls.
        return self.density * min(1.0, self.width / self.density / 600,
                                  self.height / self.density / 540)

    @property
    def w(self):
        return self.width / self.scale

    @property
    def h(self):
        return self.height / self.scale

    @property
    def stacked(self):
        return self.w < 860 or self.w / self.h < 1.15

    @property
    def padding(self):
        return 24 if self.stacked or self.w < 1000 else 32

    @property
    def header(self):
        return min(110, max(80, self.h * .13))

    @property
    def sidebar_width(self):
        return min(288, max(220, self.w * .22))

    @property
    def main_width(self):
        return self.w if self.stacked else self.w - self.sidebar_width - 32 - self.padding

    @property
    def camera_area(self):
        footer = 92 + 138 + (146 if self.trains else 0) + 32 if self.stacked else 104
        return Preview(0, round(self.header), round(self.main_width),
                       max(2, round(self.h - self.header - footer)))

    @property
    def frequency_top(self):
        area = self.camera_area
        return area.top + area.height + 20

    @property
    def slider_bounds(self):
        return (min(230, self.main_width * .34),
                self.main_width - (self.padding if self.stacked else 0),
                self.frequency_top + 44)

    @property
    def stats_top(self):
        area = self.camera_area
        return area.top + area.height + 92 if self.stacked else self.header

    @property
    def sidebar_left(self):
        return self.padding if self.stacked else self.main_width + 32

    @property
    def offset(self):
        return (0, 0)

    def point(self, x, y):
        return round(x * self.scale), round(y * self.scale)

    def logical(self, x, y):
        return x / self.scale, y / self.scale

    def preview(self, shape):
        return Preview.fit(shape, self.camera_area)

    def pixels(self, preview):
        left, top = self.point(preview.left, preview.top)
        right, bottom = self.point(preview.left + preview.width, preview.top + preview.height)
        return Preview(left, top, right - left, bottom - top)


class FrequencySlider:
    def __init__(self, frequency=250, on_change=None):
        if not MIN_HZ <= frequency <= MAX_HZ:
            raise ValueError(f"Frequency must be between {MIN_HZ} and {MAX_HZ} Hz")
        self.frequency = round(frequency)
        self.on_change = on_change
        self.dragging = False
        self.max_hz = MAX_HZ
        self.left, self.right, self.y = SLIDER_LEFT, SLIDER_RIGHT, SLIDER_Y

    @property
    def position(self):
        fraction = math.log(self.frequency / MIN_HZ) / math.log(self.max_hz / MIN_HZ)
        return round(self.left + fraction * (self.right - self.left))

    def set_from_x(self, x):
        fraction = min(1, max(0, (x - self.left) / (self.right - self.left)))
        frequency = round(MIN_HZ * (self.max_hz / MIN_HZ) ** fraction)
        if frequency != self.frequency:
            self.frequency = frequency
            if self.on_change is not None:
                self.on_change(frequency)

    def mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = (self.left - 14 <= x <= self.right + 14
                             and abs(y - self.y) <= 22)
            if self.dragging:
                self.set_from_x(x)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                self.set_from_x(x)
            else:
                self.dragging = False
        elif event == cv2.EVENT_LBUTTONUP:
            if self.dragging:
                self.set_from_x(x)
            self.dragging = False


@dataclass(frozen=True)
class Preview:
    left: int
    top: int
    width: int
    height: int

    @classmethod
    def fit(cls, shape, area=None):
        height, width = shape[:2]
        area = area or cls(0, PREVIEW_TOP, PREVIEW_WIDTH, PREVIEW_HEIGHT)
        scale = min(area.width / width, area.height / height)
        w, h = max(2, round(width * scale)), max(2, round(height * scale))
        return cls(area.left + (area.width - w) // 2, area.top + (area.height - h) // 2, w, h)

    def contains(self, x, y):
        return self.left <= x < self.left + self.width and self.top <= y < self.top + self.height

    def normalized(self, x, y):
        return (min(1.0, max(0.0, (x - self.left) / (self.width - 1))),
                min(1.0, max(0.0, (y - self.top) / (self.height - 1))))

    def point(self, x, y):
        return (round(self.left + x * (self.width - 1)), round(self.top + y * (self.height - 1)))


class TargetSelector:
    def __init__(self, box=None):
        self.box = box
        self.preview = Preview.fit((540, 960))
        self.start = self.end = None
        self.changed = False

    @property
    def dragging(self):
        return self.start is not None

    @property
    def active_box(self):
        return None if self.dragging else self.box

    @property
    def draft(self):
        if not self.dragging:
            return None
        x1, x2 = sorted((self.start[0], self.end[0]))
        y1, y2 = sorted((self.start[1], self.end[1]))
        return (x1, y1, x2, y2)

    def clear(self):
        self.box = self.start = self.end = None
        self.changed = True

    def mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and self.preview.contains(x, y):
            self.start = self.end = self.preview.normalized(x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                self.end = self.preview.normalized(x, y)
            else:
                self.start = self.end = None
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.end = self.preview.normalized(x, y)
            x1, y1, x2, y2 = self.draft
            # Ignore clicks and tiny accidental drags; keep the previous target.
            if (x2 - x1) * (self.preview.width - 1) >= 6 and (y2 - y1) * (self.preview.height - 1) >= 6:
                self.box = TargetBox(x1, y1, x2, y2)
                self.changed = True
            self.start = self.end = None
