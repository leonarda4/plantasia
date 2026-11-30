import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import cv2

import app
from motion import Person
from calibration import CalibrationStore
from controls import Layout
from display import DisplaySize
from proximity import TargetBox


class AppProximityTests(unittest.TestCase):
    def test_missing_camera_fails_before_loading_detection_model(self):
        with patch('sys.argv', ['app.py', '--source', '1', '--headless', '--no-audio']), \
             patch('app.PeopleDetector') as detector, patch('cv2.VideoCapture') as camera, \
             contextlib.redirect_stdout(io.StringIO()):
            camera.return_value.isOpened.return_value = False
            with self.assertRaisesRegex(RuntimeError, 'Cannot open camera source 1'):
                app.main()
        detector.assert_not_called()
        camera.return_value.release.assert_called_once()

    def test_default_mode_controls_audio_gain_and_cleans_up_on_camera_loss(self):
        frame = np.zeros((101, 101, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=bool)
        mask[50, 50] = True
        people = [Person((50, 50, 50, 50), mask)]
        log = io.StringIO()
        with patch('sys.argv', ['app.py', '--headless', '--target', '0.4', '0.4', '0.6', '0.6']), \
             patch('app.PeopleDetector') as detector, patch('cv2.VideoCapture') as camera, \
             patch('app.ToneOutput') as audio, patch('app.time.monotonic') as clock, \
             contextlib.redirect_stdout(log), contextlib.redirect_stderr(io.StringIO()):
            # Advance simulated capture time so the real proximity meter can ramp.
            clock.side_effect = [i * 0.1 for i in range(100)]
            detector.return_value.detect.return_value = people
            camera.return_value.read.side_effect = [(True, frame)] * 4 + [(False, None)]
            audio.return_value.tone.samplerate = 48000
            with self.assertRaisesRegex(RuntimeError, 'Camera feed stopped'):
                app.main()
        calls = audio.return_value.update.call_args_list
        self.assertEqual(calls[0].kwargs['level'], 0)
        self.assertGreater(calls[-1].kwargs['level'], 0.25)
        self.assertLessEqual(calls[-1].kwargs['level'], 1 / 3)
        self.assertEqual(calls[-1].args[0], 1)
        values = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual(values[0]['intensity_source'], 'proximity')
        self.assertEqual(values[0]['target_percent'], 33.3)
        self.assertFalse(values[0]['tone_active'])
        self.assertEqual(values[-1]['volume_percent'], 0)
        audio.return_value.close.assert_called_once()
        camera.return_value.release.assert_called_once()
        detector.return_value.close.assert_called_once()

    def test_headless_requires_calibration(self):
        frame = np.zeros((101, 101, 3), dtype=np.uint8)
        with patch('sys.argv', ['app.py', '--headless', '--no-audio', '--frames', '1']), \
             patch('app.PeopleDetector') as detector, patch('cv2.VideoCapture') as camera, \
             patch('app.CalibrationStore') as calibration, contextlib.redirect_stdout(io.StringIO()):
            detector.return_value.detect.return_value = []
            camera.return_value.read.return_value = (True, frame)
            calibration.return_value.load.return_value = None
            with self.assertRaisesRegex(RuntimeError, 'needs a target'):
                app.main()
        camera.return_value.release.assert_called_once()

    def test_draw_then_immediate_quit_saves_and_reloads_the_target(self):
        frame = np.zeros((101, 101, 3), dtype=np.uint8)
        preview = Layout().preview(frame.shape)
        expected = TargetBox(*preview.normalized(420, 300), *preview.normalized(530, 430))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'target.json'
            with patch('sys.argv', ['app.py', '--no-audio', '--calibration', str(path)]), \
                 patch('app.PeopleDetector') as detector, patch('cv2.VideoCapture') as camera, \
                 patch('cv2.namedWindow'), patch('cv2.imshow'), patch('cv2.destroyAllWindows'), \
                 patch('cv2.resizeWindow'), patch('cv2.setWindowProperty'), \
                 patch('app.display_size', return_value=DisplaySize(1280, 800, 1280, 800)), \
                 patch('cv2.setMouseCallback') as register, patch('cv2.waitKey') as wait, \
                 contextlib.redirect_stdout(io.StringIO()):
                detector.return_value.detect.return_value = []
                camera.return_value.read.return_value = (True, frame)
                def draw_and_quit(delay):
                    callback = register.call_args.args[1]
                    callback(cv2.EVENT_LBUTTONDOWN, 420, 300, 1, None)
                    callback(cv2.EVENT_LBUTTONUP, 530, 430, 0, None)
                    return ord('q')
                wait.side_effect = draw_and_quit
                app.main()
            self.assertEqual(CalibrationStore(path, 'camera:0').load(frame.shape), expected)
            log = io.StringIO()
            with patch('sys.argv', ['app.py', '--no-audio', '--headless', '--frames', '1', '--calibration', str(path)]), \
                 patch('app.PeopleDetector') as detector, patch('cv2.VideoCapture') as camera, \
                 contextlib.redirect_stdout(log):
                detector.return_value.detect.return_value = []
                camera.return_value.read.return_value = (True, frame)
                app.main()
            reading = json.loads(log.getvalue().splitlines()[0])
            self.assertEqual(reading['target_box'], list(expected.values))


if __name__ == '__main__':
    unittest.main()
