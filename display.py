"""Read the main display's point and backing-pixel sizes without extra packages."""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import math
import platform
import sys


@dataclass(frozen=True)
class DisplaySize:
    logical_width: int
    logical_height: int
    pixel_width: int
    pixel_height: int


FALLBACK_DISPLAY = DisplaySize(1280, 800, 2560, 1600)


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _Size(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]


class _Rect(ctypes.Structure):
    _fields_ = [("origin", _Point), ("size", _Size)]


class _CocoaWindowReader:
    """Typed Objective-C calls; only inspect NSApp inside this Python process."""

    def __init__(self):
        self.appkit = ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
        self.objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        self.objc.sel_registerName.argtypes = [ctypes.c_char_p]
        self.objc.sel_registerName.restype = ctypes.c_void_p
        pointer, size = ctypes.c_void_p, ctypes.c_size_t
        signature = lambda result, *args: ctypes.CFUNCTYPE(result, pointer, pointer, *args)(
            ("objc_msgSend", self.objc))
        self.pointer = signature(pointer)
        self.at_index = signature(pointer, size)
        self.count = signature(size)
        self.string = signature(ctypes.c_char_p)
        self.number = signature(ctypes.c_double)
        # Intel's ABI returns a 32-byte NSRect through an explicit output pointer.
        # Apple Silicon returns it directly, and has no objc_msgSend_stret symbol.
        if platform.machine() == "x86_64":
            self.rect_stret = ctypes.CFUNCTYPE(None, ctypes.POINTER(_Rect), pointer, pointer)(
                ("objc_msgSend_stret", self.objc))
            self.rect_direct = None
        else:
            self.rect_direct = signature(_Rect)
            self.rect_stret = None

    @lru_cache(maxsize=16)
    def selector(self, name):
        return self.objc.sel_registerName(name)

    def rect(self, receiver, name):
        selector = self.selector(name)
        if self.rect_direct is not None:
            return self.rect_direct(receiver, selector)
        result = _Rect()
        self.rect_stret(ctypes.byref(result), receiver, selector)
        return result

    def geometry(self, title):
        app = ctypes.c_void_p.in_dll(self.appkit, "NSApp").value
        if not app:
            return None
        windows = self.pointer(app, self.selector(b"windows"))
        if not windows:
            return None
        for index in range(self.count(windows, self.selector(b"count"))):
            window = self.at_index(windows, self.selector(b"objectAtIndex:"), index)
            name = self.pointer(window, self.selector(b"title"))
            if not name:
                continue
            value = self.string(name, self.selector(b"UTF8String"))
            if value is None or value.decode("utf-8", errors="replace") != title:
                continue
            content = self.pointer(window, self.selector(b"contentView"))
            if not content:
                return None
            bounds = self.rect(content, b"bounds")
            scale = self.number(window, self.selector(b"backingScaleFactor"))
            return bounds.size.width, bounds.size.height, scale
        return None


@lru_cache(maxsize=1)
def _cocoa_window_reader():
    return _CocoaWindowReader()


def window_size(title):
    """Return the current named window's drawable size, or None if unavailable.

    Call on the UI thread after creating the window. The bounds are read afresh
    each time, including while resizing or moving between Retina/non-Retina
    screens. Unlike OpenCV's Cocoa getWindowImageRect, these are actual content
    dimensions rather than the dimensions of the last submitted image.
    """
    if sys.platform != "darwin":
        return None
    try:
        geometry = _cocoa_window_reader().geometry(title)
        if geometry is None:
            return None
        width, height, scale = geometry
        if (not all(math.isfinite(n) for n in geometry)
                or not 16 <= width <= 32768 or not 16 <= height <= 32768
                or not 1 <= scale <= 4):
            return None
        pixels_w, pixels_h = round(width * scale), round(height * scale)
        if max(pixels_w, pixels_h) > 32768:
            return None
        return DisplaySize(round(width), round(height), pixels_w, pixels_h)
    except (OSError, AttributeError, TypeError, ValueError, OverflowError):
        return None


def display_size():
    """Return the main screen's logical points and current backing pixels.

    On a Retina display, backing pixels can exceed the physical panel size when
    macOS uses a scaled desktop. Rendering at this size keeps text sharp before
    the window compositor scales it. Other platforms use a 2x fallback canvas.
    """
    if sys.platform != "darwin":
        return FALLBACK_DISPLAY
    try:
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGMainDisplayID.argtypes = []
        cg.CGMainDisplayID.restype = ctypes.c_uint32
        cg.CGDisplayCopyDisplayMode.argtypes = [ctypes.c_uint32]
        cg.CGDisplayCopyDisplayMode.restype = ctypes.c_void_p
        cg.CGDisplayModeRelease.argtypes = [ctypes.c_void_p]
        cg.CGDisplayModeRelease.restype = None
        getters = []
        for name in ("CGDisplayModeGetWidth", "CGDisplayModeGetHeight",
                     "CGDisplayModeGetPixelWidth", "CGDisplayModeGetPixelHeight"):
            getter = getattr(cg, name)
            getter.argtypes = [ctypes.c_void_p]
            getter.restype = ctypes.c_size_t
            getters.append(getter)
        mode = cg.CGDisplayCopyDisplayMode(cg.CGMainDisplayID())
        if not mode:
            return FALLBACK_DISPLAY
        try:
            width, height, pixels_w, pixels_h = (int(getter(mode)) for getter in getters)
        finally:
            cg.CGDisplayModeRelease(mode)
        if (not all(16 <= n <= 32768 for n in (width, height, pixels_w, pixels_h))
                or not width <= pixels_w <= width * 4
                or not height <= pixels_h <= height * 4):
            return FALLBACK_DISPLAY
        return DisplaySize(width, height, pixels_w, pixels_h)
    except (OSError, AttributeError, TypeError, ValueError, OverflowError):
        return FALLBACK_DISPLAY
