import contextlib
import io
import unittest
from unittest.mock import patch

import app


class TrainIntegrationTests(unittest.TestCase):
    def test_train_only_reuses_one_output_and_skips_camera_and_people_tone(self):
        with patch('sys.argv', ['app.py', '--train-only', '--train-test', '--headless', '--frames', '2',
                                '--train-frequency', '75', '--train-duration', '4', '--train-amplitude', '0.1']), \
             patch('app.ToneOutput') as audio, patch('app.TrainService') as service, \
             patch('app.PeopleDetector') as detector, patch('cv2.VideoCapture') as camera, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            audio.return_value.tone.samplerate = 48000
            app.main()
        camera.assert_not_called()
        detector.assert_not_called()
        audio.assert_called_once_with(0, None, 250)
        audio.return_value.configure_train.assert_called_once_with(75, 4, 0.1)
        audio.return_value.update.assert_called_with(0, False, force=False, level=0)
        service.assert_called_once_with(app.DEFAULT_TIMETABLE, app.DEFAULT_LOG, audio.return_value, 75, 4, 0.1)
        service.return_value.start.assert_called_once()
        service.return_value.manual_trigger.assert_called_once()
        service.return_value.close.assert_called_once()
        audio.return_value.close.assert_called_once()

    def test_space_mutes_people_while_manual_train_and_train_toggle_stay_independent(self):
        with patch('sys.argv', ['app.py', '--demo', '--trains', '--frames', '4']), \
             patch('app.ToneOutput') as audio, patch('app.TrainService') as service, \
             patch('cv2.namedWindow'), patch('cv2.resizeWindow'), patch('cv2.setMouseCallback'), \
             patch('cv2.setWindowProperty'), \
             patch('cv2.imshow'), patch('cv2.destroyAllWindows'), \
             patch('cv2.getWindowProperty', return_value=1), \
             patch('cv2.waitKey', side_effect=[ord(' '), ord('t'), ord('g'), ord('q')]), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            audio.return_value.tone.samplerate = 48000
            service.return_value.status.return_value = {
                'enabled': True, 'active': False, 'audio_enabled': True, 'error': None,
                'frequency_hz': 60, 'duration_seconds': 10, 'next': None, 'countdown_seconds': None}
            app.main()
        audio.assert_called_once()  # Both layers share the same output stream.
        self.assertTrue(any(call.args[1] for call in audio.return_value.update.call_args_list))
        service.return_value.manual_trigger.assert_called_once()
        service.return_value.set_enabled.assert_called_once_with(False)
        service.return_value.close.assert_called_once()

    def test_disabled_train_layer_does_not_load_timetable_or_start_worker(self):
        with patch('sys.argv', ['app.py', '--demo', '--no-audio', '--no-trains', '--headless', '--frames', '1',
                                '--train-timetable', '/missing/timetable.json']), \
             patch('app.TrainService') as service, contextlib.redirect_stdout(io.StringIO()):
            app.main()
        service.assert_not_called()

    def test_no_audio_is_global_even_with_manual_train_trigger(self):
        with patch('sys.argv', ['app.py', '--train-only', '--no-audio', '--train-test', '--headless', '--frames', '1']), \
             patch('app.ToneOutput') as audio, patch('app.TrainService') as service, \
             contextlib.redirect_stdout(io.StringIO()):
            app.main()
        audio.assert_not_called()
        self.assertIsNone(service.call_args.args[2])
        service.return_value.manual_trigger.assert_called_once()


if __name__ == '__main__':
    unittest.main()
