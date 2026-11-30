import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from display import DisplaySize, FALLBACK_DISPLAY, display_size, window_size


def core_graphics():
    return SimpleNamespace(
        CGMainDisplayID=Mock(return_value=1),
        CGDisplayCopyDisplayMode=Mock(return_value=123),
        CGDisplayModeRelease=Mock(),
        CGDisplayModeGetWidth=Mock(return_value=1440),
        CGDisplayModeGetHeight=Mock(return_value=900),
        CGDisplayModeGetPixelWidth=Mock(return_value=2880),
        CGDisplayModeGetPixelHeight=Mock(return_value=1800),
    )


class DisplayTests(unittest.TestCase):
    def test_retina_points_and_pixels_are_distinct_and_native_mode_is_released(self):
        cg = core_graphics()
        with patch("display.sys.platform", "darwin"), patch("display.ctypes.CDLL", return_value=cg):
            self.assertEqual(display_size(), DisplaySize(1440, 900, 2880, 1800))
        cg.CGDisplayModeRelease.assert_called_once_with(123)

    def test_invalid_native_dimensions_use_fallback(self):
        cg = core_graphics()
        cg.CGDisplayModeGetPixelWidth.return_value = 0
        with patch("display.sys.platform", "darwin"), patch("display.ctypes.CDLL", return_value=cg):
            self.assertEqual(display_size(), FALLBACK_DISPLAY)
        cg.CGDisplayModeRelease.assert_called_once_with(123)

    def test_failed_read_still_releases_native_mode(self):
        cg = core_graphics()
        cg.CGDisplayModeGetWidth.side_effect = ValueError("Unavailable display")
        with patch("display.sys.platform", "darwin"), patch("display.ctypes.CDLL", return_value=cg):
            self.assertEqual(display_size(), FALLBACK_DISPLAY)
        cg.CGDisplayModeRelease.assert_called_once_with(123)

    def test_non_mac_fallback_does_not_load_core_graphics(self):
        with patch("display.sys.platform", "linux"), patch("display.ctypes.CDLL") as native:
            self.assertEqual(display_size(), FALLBACK_DISPLAY)
        native.assert_not_called()

    def test_window_size_tracks_resizing_and_a_change_of_display_scale(self):
        reader = Mock()
        reader.geometry.side_effect = [(1440, 878, 2), (1000, 700, 1)]
        with patch("display.sys.platform", "darwin"), patch("display._cocoa_window_reader", return_value=reader):
            self.assertEqual(window_size("enactive desert"), DisplaySize(1440, 878, 2880, 1756))
            self.assertEqual(window_size("enactive desert"), DisplaySize(1000, 700, 1000, 700))
        self.assertEqual(reader.geometry.call_count, 2)

    def test_unavailable_or_invalid_window_geometry_is_not_a_screen_size(self):
        reader = Mock()
        reader.geometry.side_effect = [None, (0, 0, 2), (1440, 900, float("nan"))]
        with patch("display.sys.platform", "darwin"), patch("display._cocoa_window_reader", return_value=reader):
            for _ in range(3):
                self.assertIsNone(window_size("enactive desert"))

    def test_non_mac_window_query_does_not_load_cocoa(self):
        with patch("display.sys.platform", "linux"), patch("display._cocoa_window_reader") as native:
            self.assertIsNone(window_size("enactive desert"))
        native.assert_not_called()


if __name__ == "__main__":
    unittest.main()
