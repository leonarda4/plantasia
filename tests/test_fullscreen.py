import contextlib
import io
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import app
from controls import Layout, TargetSelector
from display import DisplaySize
from motion import Reading
from ui import Canvas, dashboard, text_mask


class FullscreenTests(unittest.TestCase):
    def run_app(self, flags=(), keys=(ord('q'),), on_key=None, viewports=None):
        calls, rendered = [], []
        screen = DisplaySize(1440, 900, 2880, 1800)

        def render(*args, **kwargs):
            panel = dashboard(*args, **kwargs)
            slider, selector = args[10:12]
            rendered.append((kwargs['layout'], selector.box, slider.frequency,
                             (slider.left, slider.right, slider.y)))
            return panel

        key_index = 0

        def key(delay):
            nonlocal key_index
            if on_key:
                on_key(register.call_args.args[1], key_index)
            result = keys[key_index]
            key_index += 1
            return result

        with patch('sys.argv', ['app.py', '--demo', '--no-audio', *flags]), \
             patch('app.display_size', return_value=screen), \
             patch('app.current_window_size', return_value=screen, side_effect=viewports), \
             patch('app.dashboard', side_effect=render), \
             patch('cv2.namedWindow') as window, patch('cv2.resizeWindow'), \
             patch('cv2.setMouseCallback') as register, patch('cv2.destroyAllWindows'), \
             patch('cv2.setWindowProperty', side_effect=lambda *a: calls.append(('fullscreen', a[2]))), \
             patch('cv2.imshow', side_effect=lambda name, image: calls.append(('frame', image.shape))), \
             patch('cv2.getWindowProperty', return_value=1), \
             patch('cv2.waitKey', side_effect=key), contextlib.redirect_stdout(io.StringIO()) as log:
            app.main()
        window.assert_called_once_with(app.WINDOW_NAME, cv2.WINDOW_NORMAL)
        return calls, log.getvalue(), rendered

    def test_fullscreen_starts_after_first_retina_frame_and_f_toggles_it(self):
        calls, _, _ = self.run_app(keys=(ord('f'), ord('q')))
        self.assertEqual(calls[:3], [('frame', (1800, 2880, 3)),
                                    ('fullscreen', cv2.WINDOW_FULLSCREEN),
                                    ('fullscreen', cv2.WINDOW_NORMAL)])

    def test_windowed_is_opt_in_and_f_can_enter_fullscreen(self):
        calls, _, _ = self.run_app(flags=('--windowed',), keys=(ord('f'), ord('q')))
        self.assertEqual([item for item in calls if item[0] == 'fullscreen'],
                         [('fullscreen', cv2.WINDOW_FULLSCREEN)])

    def test_retina_mouse_coordinates_still_reach_dynamic_slider_endpoints(self):
        layout = Layout(2880, 1800, density=2)
        left, right, y = layout.slider_bounds

        def drag(mouse, index):
            for event, x, flags in ((cv2.EVENT_LBUTTONDOWN, left, 1),
                                    (cv2.EVENT_LBUTTONUP, right, 0)):
                mouse(event, *layout.point(x, y), flags, None)

        _, log, _ = self.run_app(on_key=drag)
        self.assertIn('"tone_hz": 20000', log)

    def test_resize_reflows_and_keeps_target_and_slider_mouse_alignment(self):
        sizes = [(1440, 900), (900, 650), (600, 900), (600, 900)]
        layouts = [Layout(w * 2, h * 2, density=2) for w, h in sizes]
        viewports = [DisplaySize(w, h, w * 2, h * 2) for w, h in sizes[1:]]

        def interact(mouse, index):
            layout = layouts[index]
            if index in (0, 2):
                bounds = (.3, .25, .6, .75) if index == 0 else (.2, .2, .8, .8)
                preview = layout.preview((540, 960))
                for event, point, flags in (
                        (cv2.EVENT_LBUTTONDOWN, preview.point(*bounds[:2]), 1),
                        (cv2.EVENT_LBUTTONUP, preview.point(*bounds[2:]), 0)):
                    mouse(event, *layout.point(*point), flags, None)
            elif index == 1:
                left, right, y = layout.slider_bounds
                mouse(cv2.EVENT_LBUTTONDOWN, *layout.point(left, y), 1, None)
                mouse(cv2.EVENT_LBUTTONUP, *layout.point(right, y), 0, None)

        calls, _, rendered = self.run_app(keys=(-1, -1, -1, ord('q')),
                                          on_key=interact, viewports=viewports)
        self.assertEqual([shape for name, shape in calls if name == 'frame'],
                         [(h * 2, w * 2, 3) for w, h in sizes])
        self.assertEqual([item[0].stacked for item in rendered], [False, False, True, True])
        self.assertEqual([item[0] for item in rendered], layouts)
        self.assertNotEqual(rendered[0][3], rendered[1][3])
        self.assertNotEqual(rendered[1][3], rendered[2][3])
        # A window resize alone preserves the normalized target selected previously.
        self.assertEqual(rendered[1][1], rendered[2][1])
        for actual, expected in zip(rendered[1][1].values, (.3, .25, .6, .75)):
            self.assertAlmostEqual(actual, expected, delta=.003)
        for actual, expected in zip(rendered[3][1].values, (.2, .2, .8, .8)):
            self.assertAlmostEqual(actual, expected, delta=.003)
        self.assertEqual(rendered[2][2], 20000)
        self.assertEqual(rendered[3][2], 20000)

    def test_camera_render_and_selection_share_bounds_in_wide_and_stacked_layouts(self):
        frame = np.full((540, 960, 3), (61, 92, 130), np.uint8)
        reading = Reading(0, 0, 0, 0, 0, 3, 'proximity')
        for width, height in ((1280, 800), (1440, 766), (900, 650), (600, 900), (480, 640)):
            with self.subTest(viewport=(width, height)):
                layout = Layout(width * 2, height * 2, density=2, trains=True)
                preview = layout.preview(frame.shape)
                pixels = layout.pixels(preview)
                selector = TargetSelector()
                selector.preview = preview
                image = dashboard(cv2, np, frame, [], reading, 'camera', 30, False, 0,
                                  selector=selector, layout=layout)
                self.assertEqual(image.shape, (height * 2, width * 2, 3))
                self.assertTrue(np.all(image[pixels.top:pixels.top + pixels.height,
                                             pixels.left:pixels.left + pixels.width] == frame[0, 0]))
                self.assertGreaterEqual(pixels.left, 0)
                self.assertGreaterEqual(pixels.top, 0)
                self.assertLessEqual(pixels.left + pixels.width, layout.width)
                self.assertLessEqual(pixels.top + pixels.height, layout.height)
                # The fitted image is never stretched to fill a different aspect ratio.
                self.assertAlmostEqual(pixels.width / pixels.height, 960 / 540,
                                       delta=3 / pixels.height)
                for event, point, flags in (
                        (cv2.EVENT_LBUTTONDOWN, preview.point(.3, .25), 1),
                        (cv2.EVENT_LBUTTONUP, preview.point(.6, .75), 0)):
                    selector.mouse(event, *layout.logical(*layout.point(*point)), flags, None)
                for actual, expected in zip(selector.box.values, (.3, .25, .6, .75)):
                    self.assertAlmostEqual(actual, expected, delta=.006)
                saved = selector.box
                left, right, y = layout.slider_bounds
                selector.mouse(cv2.EVENT_LBUTTONDOWN, left, y, 1, None)
                selector.mouse(cv2.EVENT_LBUTTONUP, right, y, 0, None)
                self.assertEqual(selector.box, saved)

    def test_text_is_rasterized_at_retina_density_without_layout_zoom(self):
        for width, height in ((1440, 900), (900, 650), (600, 900)):
            with self.subTest(viewport=(width, height)):
                layout = Layout(width * 2, height * 2, density=2)
                with patch('ui.text_mask', wraps=text_mask) as masks:
                    Canvas(layout).text('frequency', 40, 70, 20)
                self.assertEqual(masks.call_args.args[1], 40)


if __name__ == '__main__':
    unittest.main()
