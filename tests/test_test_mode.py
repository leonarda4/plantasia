import contextlib
import io
import json
import unittest
from unittest.mock import patch

import app


class TestModeTests(unittest.TestCase):
    def test_no_camera_or_detector_and_full_output_with_slider_frequency(self):
        log = io.StringIO()
        with patch('sys.argv', ['app.py', '--test-mode', '--headless', '--frames', '2',
                                '--frequency', '700']), \
             patch('app.PeopleDetector') as detector, \
             patch('cv2.VideoCapture') as camera, \
             patch('app.MotionMeter') as meter, \
             patch('app.ToneOutput') as audio, contextlib.redirect_stdout(log), \
             contextlib.redirect_stderr(io.StringIO()):
            audio.return_value.tone.samplerate = 48000
            app.main()
        detector.assert_not_called()
        camera.assert_not_called()
        meter.return_value.update.assert_not_called()
        audio.assert_called_once_with(0.08, None, 700)
        audio.return_value.update.assert_called_with(0, False, force=True, level=1)
        audio.return_value.close.assert_called_once()
        values = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual(values[0]['vibration_percent'], 100)
        self.assertEqual(values[0]['pwm_value'], 255)
        self.assertIsNone(values[0]['people'])
        self.assertTrue(values[0]['tone_active'])
        self.assertEqual(values[0]['tone_hz'], 700)
        self.assertFalse(values[-1]['tone_active'])
