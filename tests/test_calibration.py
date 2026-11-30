import json
from pathlib import Path
import tempfile
import unittest

import cv2

from calibration import CalibrationStore
from controls import FrequencySlider, Preview, TargetSelector, SLIDER_LEFT, SLIDER_RIGHT, SLIDER_Y
from proximity import TargetBox


class CalibrationTests(unittest.TestCase):
    def test_save_load_reset_are_scoped_to_each_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'targets.json'
            first, second = CalibrationStore(path, 'camera:0'), CalibrationStore(path, 'camera:1')
            box = TargetBox(0.4, 0.3, 0.6, 0.7)
            self.assertIsNone(first.load((540, 960)))
            first.save(box, (540, 960))
            self.assertEqual(first.load((1080, 1920)), box)
            self.assertIsNone(second.load((540, 960)))
            second.save(box, (540, 960))
            first.save(None, (540, 960))
            self.assertIsNone(first.load((540, 960)))
            self.assertEqual(second.load((540, 960)), box)

    def test_wrong_aspect_ratio_requires_new_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            store = CalibrationStore(Path(directory) / 'target.json', 'camera:0')
            store.save(TargetBox(0.4, 0.3, 0.6, 0.7), (540, 960))
            with self.assertRaisesRegex(ValueError, 'aspect ratio'):
                store.load((960, 540))

    def test_corrupt_calibration_is_reported_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'target.json'
            store = CalibrationStore(path, 'camera:0')
            for raw in ('{broken', json.dumps({'version': 100, 'sources': {}})):
                path.write_text(raw)
                with self.assertRaises(ValueError):
                    store.load((540, 960))
                self.assertEqual(path.read_text(), raw)

    def test_reverse_drag_uses_actual_letterboxed_preview(self):
        selector = TargetSelector()
        selector.preview = Preview.fit((1000, 500))
        p = selector.preview
        selector.mouse(cv2.EVENT_LBUTTONDOWN, p.left + p.width - 1, p.top + p.height - 1, 1, None)
        selector.mouse(cv2.EVENT_MOUSEMOVE, p.left, p.top, 1, None)
        self.assertIsNone(selector.active_box)
        selector.mouse(cv2.EVENT_LBUTTONUP, p.left, p.top, 0, None)
        self.assertEqual(selector.box, TargetBox(0, 0, 1, 1))
        self.assertTrue(selector.changed)

    def test_slider_and_letterbox_clicks_do_not_change_target(self):
        box = TargetBox(0.4, 0.3, 0.6, 0.7)
        selector, slider = TargetSelector(box), FrequencySlider()
        selector.preview = Preview.fit((1000, 500))
        for control in (selector, slider):
            control.mouse(cv2.EVENT_LBUTTONDOWN, SLIDER_LEFT, SLIDER_Y, 1, None)
            control.mouse(cv2.EVENT_LBUTTONUP, SLIDER_RIGHT, SLIDER_Y, 0, None)
        self.assertEqual(slider.frequency, 20000)
        selector.mouse(cv2.EVENT_LBUTTONDOWN, 1, 150, 1, None)
        selector.mouse(cv2.EVENT_LBUTTONUP, 20, 250, 0, None)
        self.assertEqual(selector.box, box)
        self.assertFalse(selector.changed)

    def test_accidental_click_keeps_box_and_reset_clears_it(self):
        box = TargetBox(0.4, 0.3, 0.6, 0.7)
        selector = TargetSelector(box)
        selector.mouse(cv2.EVENT_LBUTTONDOWN, 200, 200, 1, None)
        selector.mouse(cv2.EVENT_LBUTTONUP, 201, 201, 0, None)
        self.assertEqual(selector.box, box)
        selector.clear()
        self.assertIsNone(selector.active_box)
        self.assertTrue(selector.changed)


if __name__ == '__main__':
    unittest.main()
