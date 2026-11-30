"""Offline typography and the installation's minimal camera dashboard."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from controls import FrequencySlider, Layout

WINDOW_NAME = "enactive desert"
# OpenCV colours are BGR. All interface colours are deliberately neutral.
PAPER = (233, 235, 235)
INK = (15, 15, 15)
SECONDARY = (111, 111, 108)
RULE = (202, 204, 204)
WHITE = (250, 250, 248)
FONTS = Path(__file__).parent / "assets" / "fonts"


@lru_cache(maxsize=24)
def font(size, weight=400, barcode=False):
    name = "LibreBarcode128Text-Regular.ttf" if barcode else "LibreFranklin[wght].ttf"
    face = ImageFont.truetype(str(FONTS / name), size)
    if not barcode:
        face.set_variation_by_axes([weight])
    return face


@lru_cache(maxsize=512)
def text_mask(value, size, weight, barcode):
    """Cache small glyph masks instead of converting the full video frame to PIL."""
    face = font(size, weight, barcode)
    left, top, right, bottom = face.getbbox(value)
    mask = Image.new("L", (max(1, right - left), max(1, bottom - top)))
    ImageDraw.Draw(mask).text((-left, -top), value, font=face, fill=255)
    return np.asarray(mask, dtype=np.float32)[..., None] / 255


def text(panel, value, x, y, size=16, color=INK, weight=400, barcode=False, width=None):
    value = str(value)
    if barcode:
        # Libre Barcode's encoded space has bars above a blank text caption.
        value = value.replace(" ", "\u00c2")
    if width is not None:
        face = font(size, weight, barcode)
        if face.getlength(value) > width:
            while value and face.getlength(value + "…") > width:
                value = value[:-1]
            value += "…"
    if not value:
        return
    mask = text_mask(value, size, weight, barcode)
    h = min(mask.shape[0], panel.shape[0] - y)
    w = min(mask.shape[1], panel.shape[1] - x)
    if min(h, w) <= 0 or min(x, y) < 0:
        return
    region = panel[y:y + h, x:x + w]
    alpha = mask[:h, :w]
    region[:] = region * (1 - alpha) + np.asarray(color) * alpha


def right_text(panel, value, right, y, size=16, color=INK):
    width = text_mask(str(value), size, 400, False).shape[1]
    text(panel, value, right - width, y, size, color)


class Canvas:
    """Draw at the final pixel size, including font rasterization and strokes."""
    def __init__(self, layout):
        self.layout = layout
        self.image = np.full((layout.height, layout.width, 3), PAPER, dtype=np.uint8)

    def size(self, value):
        return max(1, round(value * self.layout.scale))

    def text(self, value, x, y, size=16, color=INK, weight=400, barcode=False, width=None):
        x, y = self.layout.point(x, y)
        text(self.image, value, x, y, self.size(size), color, weight, barcode,
             None if width is None else self.size(width))

    def right_text(self, value, right, y, size=16, color=INK):
        right, y = self.layout.point(right, y)
        right_text(self.image, value, right, y, self.size(size), color)

    def line(self, a, b, color, thickness=1, line_type=cv2.LINE_AA):
        cv2.line(self.image, self.layout.point(*a), self.layout.point(*b), color,
                 self.size(thickness), line_type)

    def rectangle(self, a, b, color, thickness=1, line_type=cv2.LINE_AA):
        cv2.rectangle(self.image, self.layout.point(*a), self.layout.point(*b), color,
                      thickness if thickness < 0 else self.size(thickness), line_type)

    def circle(self, center, radius, color, thickness=1, line_type=cv2.LINE_AA):
        cv2.circle(self.image, self.layout.point(*center), self.size(radius), color,
                   thickness if thickness < 0 else self.size(thickness), line_type)

    def polylines(self, contours, closed, color, thickness=1, line_type=cv2.LINE_AA):
        scaled = [np.array([self.layout.point(*point) for point in points], dtype=np.int32)
                  for points in contours]
        cv2.polylines(self.image, scaled, closed, color, self.size(thickness), line_type)


def train_block(canvas, status, x, y, width, compact=False, horizontal=False):
    right = x + width
    state = ("error" if status["error"] else "off" if not status["enabled"] else
             "silent" if not status["audio_enabled"] else "playing" if status["active"] else "ready")
    canvas.line((x, y), (right, y), RULE)
    canvas.text("train", x, y + 15, 14, SECONDARY)
    canvas.right_text(state, x + width * .38 if horizontal else right, y + 15, 12, SECONDARY)
    canvas.text(f"{status['frequency_hz']:g} Hz", x, y + 40, 26)
    canvas.right_text(f"{status['duration_seconds']:g} s", x + width * .38 if horizontal else right,
                      y + 48, 15)
    next_x = x + width * .51 if horizontal else x
    next_y = y + 15 if horizontal else y + (79 if compact else 98)
    next_width = right - next_x
    canvas.text("next", next_x, next_y, 12, SECONDARY)
    upcoming = status["next"]
    if not upcoming:
        canvas.text("—", next_x, next_y + 21, 24)
        return
    canvas.text(f"{upcoming['line']} · {upcoming['arrival'][11:16]}", next_x, next_y + 21, 24, width=next_width)
    canvas.text(upcoming["destination"], next_x, next_y + 54, 13, SECONDARY, width=next_width)
    remaining = max(0, status["countdown_seconds"] or 0)
    countdown = f"{remaining // 3600:02}:{remaining % 3600 // 60:02}:{remaining % 60:02}"
    countdown_y = y + 102 if horizontal else next_y + 83
    canvas.text("in", x, countdown_y + 5, 12, SECONDARY)
    if horizontal:
        canvas.text(countdown, x + 28, countdown_y, 22)
    else:
        canvas.right_text(countdown, right, countdown_y, 22)
    day = ".".join(reversed(upcoming["arrival"][:10].split("-")))
    canvas.right_text(day, right, countdown_y + (5 if horizontal else 30), 11, SECONDARY)


def dashboard(cv2, np, frame, people, reading, mode, fps, muted, phase, audio_enabled=False,
              slider=None, selector=None, notice="", train_status=None, layout=None):
    layout = layout or Layout(trains=train_status is not None)
    slider = slider if slider is not None else FrequencySlider()
    slider.left, slider.right, slider.y = layout.slider_bounds
    canvas = Canvas(layout)
    panel = canvas.image
    preview = layout.preview(frame.shape)
    pixels = layout.pixels(preview)
    proximity = reading.intensity == "proximity"
    output = 0.0 if muted else reading.level
    pad, right = layout.padding, layout.w - layout.padding
    canvas.text("enactive desert", pad, 28, 52, barcode=True)
    header_label = {"camera": "live", "demo": "demo", "test": "sound test", "train": "trains"}[mode]
    if layout.stacked:
        canvas.right_text(header_label, right, 48, 13, SECONDARY)
    else:
        canvas.text(header_label, layout.sidebar_left, 48, 14, SECONDARY)
        if mode in ("camera", "demo"):
            canvas.right_text(f"{fps:.0f} fps", right, 48, 14, SECONDARY)

    if mode in ("test", "train"):
        area = layout.camera_area
        canvas.rectangle((area.left, area.top), (area.left + area.width, area.top + area.height),
                         (224, 227, 227), -1)
        center = area.top + area.height / 2
        active = (train_status and train_status["active"]) if mode == "train" else output > 0
        amplitude = min(32, area.height * .12) if active else 0
        points = np.array([(x, center + amplitude * np.sin(x / 38 + phase))
                           for x in range(round(pad * 2), round(area.width - pad * 2))])
        canvas.polylines([points], False, INK)
    else:
        image = cv2.resize(frame, (pixels.width, pixels.height))
        sx = (pixels.width - 1) / max(1, frame.shape[1] - 1)
        sy = (pixels.height - 1) / max(1, frame.shape[0] - 1)
        for index, person in enumerate(people):
            contribution = reading.contributions[index] if proximity else None
            color = WHITE if not contribution or contribution.counted else RULE
            if person.mask is not None:
                mask = cv2.resize(person.mask.astype(np.uint8), (pixels.width, pixels.height),
                                  interpolation=cv2.INTER_NEAREST)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, contours, -1, color, canvas.size(1), cv2.LINE_AA)
            x1, y1, x2, y2 = person.box
            a = (max(0, round(x1 * sx)), max(0, round(y1 * sy)))
            b = (min(pixels.width - 1, round(x2 * sx)), min(pixels.height - 1, round(y2 * sy)))
            for x, y, dx, dy in ((a[0], a[1], 1, 1), (b[0], a[1], -1, 1),
                                 (a[0], b[1], 1, -1), (b[0], b[1], -1, -1)):
                cv2.line(image, (x, y), (x + canvas.size(9) * dx, y), color, canvas.size(1), cv2.LINE_AA)
                cv2.line(image, (x, y), (x, y + canvas.size(9) * dy), color, canvas.size(1), cv2.LINE_AA)
            label = f"{index + 1:02}"
            if contribution and not contribution.measured and reading.target_box:
                label += " ?"
            text(image, label, a[0], max(canvas.size(4), a[1] - canvas.size(22)), canvas.size(14), color)
        panel[pixels.top:pixels.top + pixels.height, pixels.left:pixels.left + pixels.width] = image
        if proximity:
            values = selector.draft if selector and selector.dragging else reading.target_box
            if values:
                x1, y1, x2, y2 = values
                a, b = preview.point(x1, y1), preview.point(x2, y2)
                canvas.rectangle(a, b, INK, 3)
                canvas.rectangle(a, b, WHITE)
                canvas.text("object", a[0] + 7, a[1] + 9, 14, WHITE)

    x, y = layout.sidebar_left, layout.stats_top
    width = right - x
    stacked = layout.stacked
    compact = layout.h - y - pad < 640
    step = width / 3 if stacked else width * .54
    value_size = 36 if stacked or compact else 42
    canvas.text("people", x, y, 14, SECONDARY)
    canvas.text("overlap" if proximity else "motion", x + step, y, 14, SECONDARY)
    canvas.text("—" if mode in ("test", "train") else f"{reading.people:02}", x, y + 25, value_size)
    touching = sum(c.touching and c.counted for c in reading.contributions)
    other = f"{touching}/{reading.people_max}" if proximity else f"{reading.motion * 100:.0f}%"
    canvas.text("—" if mode in ("test", "train") else other, x + step, y + 28, value_size - 5)
    volume_x = x + step * 2 if stacked else x
    volume_y = y if stacked else y + (82 if compact else 115)
    volume_right = right
    canvas.text("volume", volume_x, volume_y, 14, SECONDARY)
    canvas.text(f"{output * 100:.0f}%", volume_x, volume_y + 25, value_size if stacked else 44)
    bar_y = volume_y + (76 if stacked or compact else 88)
    canvas.line((volume_x, bar_y), (volume_right, bar_y), RULE, 2)
    if output > 0:
        canvas.line((volume_x, bar_y), (volume_x + (volume_right - volume_x) * output, bar_y), INK, 2)
    if proximity:
        target_y = y + 81 if stacked else bar_y + 15
        canvas.text("target", x, target_y, 12, SECONDARY)
        canvas.right_text(f"{reading.target * 100:.0f}%", x + step * 1.6 if stacked else right,
                          target_y, 12, SECONDARY)
        chosen = sorted((c for c in reading.contributions if c.counted), key=lambda c: c.share, reverse=True)[:3]
        for i, contribution in enumerate(chosen):
            col = x + i * width / 3
            share_y = y + 108 if stacked else target_y + (26 if compact else 38)
            canvas.text(f"{contribution.person_index + 1:02}", col, share_y, 11, SECONDARY)
            if stacked or compact:
                canvas.text(f"{contribution.share / reading.people_max * 100:.0f}%", col + 25, share_y - 2, 16)
            else:
                canvas.text(f"{contribution.share / reading.people_max * 100:.0f}%", col, share_y + 20, 20)
    if train_status is not None:
        train_y = y + 138 if stacked else y + (228 if compact else 340)
        train_block(canvas, train_status, x, train_y, width, compact=compact, horizontal=stacked)

    frequency_y = layout.frequency_top
    canvas.text("frequency", pad, frequency_y, 18)
    canvas.text(f"{slider.frequency} Hz", pad, frequency_y + 31, 28)
    canvas.line((slider.left, slider.y), (slider.right, slider.y), RULE, 2)
    canvas.line((slider.left, slider.y), (slider.position, slider.y), INK, 2)
    canvas.circle((slider.position, slider.y), 8, INK, -1)
    status = "muted" if muted else "off" if not audio_enabled else "playing" if output > 0 else "silent"
    if mode != "train":
        canvas.text(("people " if train_status is not None else "audio ") + status,
                    x, layout.h - 22, 12, SECONDARY)
    if proximity:
        target_state = ("selecting" if selector and selector.dragging else
                        "set object" if not reading.target_box else "object set")
        if "could not save" in notice or "unavailable" in notice:
            target_state = "save error" if "could not save" in notice else "reset object"
        canvas.right_text(target_state, right, layout.h - 22, 12, SECONDARY)
    return panel

