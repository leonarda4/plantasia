import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tone import SineTone, ToneOutput


class ToneTests(unittest.TestCase):
    def test_frequency_is_250_hz_at_common_device_rates(self):
        for rate in (44100, 48000):
            tone = SineTone(rate)
            tone.render(rate // 10, True)  # Complete fade-in.
            samples = tone.render(rate, True)
            peak = np.argmax(np.abs(np.fft.rfft(samples)))
            self.assertEqual(peak, 250)
            self.assertLessEqual(float(np.abs(samples).max()), 0.080001)

    def test_silent_until_enabled_and_after_fade_out(self):
        tone = SineTone(48000)
        self.assertFalse(tone.render(1000, False).any())
        self.assertTrue(tone.render(1000, True).any())
        tone.render(1000, False)
        self.assertFalse(tone.render(1000, False).any())

    def test_phase_is_continuous_across_audio_blocks(self):
        split, whole = SineTone(48000), SineTone(48000)
        samples = np.concatenate([split.render(512, True) for _ in range(20)])
        np.testing.assert_allclose(samples, whole.render(512 * 20, True), atol=1e-7)

    def output(self):
        output = ToneOutput.__new__(ToneOutput)
        output.stream = Mock(active=True)
        output.tone = SineTone(48000)
        output.requested_frequency = 250
        output.request = (False, 0)
        output.train = None
        return output

    def test_presence_mute_and_absence_control_tone(self):
        output = self.output()
        with patch('tone.time.monotonic', return_value=10):
            output.update(3)
            self.assertEqual(output.request, (True, 11))
            output.update(1, muted=True)
            self.assertEqual(output.request, (False, 11))
            output.update(0)
            self.assertEqual(output.request, (False, 11))

    def test_forced_test_tone_still_respects_mute(self):
        output = self.output()
        with patch('tone.time.monotonic', return_value=10):
            output.update(0, force=True)
            self.assertEqual(output.request, (True, 11))
            output.update(0, muted=True, force=True)
            self.assertEqual(output.request, (False, 11))

    def test_stalled_camera_silences_all_channels(self):
        output = self.output()
        block = np.zeros((1024, 4), dtype=np.float32)
        output.request = (True, 11)
        with patch('tone.time.monotonic', return_value=10):
            output._callback(block, 1024, None, None)
        self.assertTrue(block.any())
        np.testing.assert_array_equal(block[:, 0], block[:, 3])
        with patch('tone.time.monotonic', return_value=12):
            output._callback(block, 1024, None, None)
            output._callback(block, 1024, None, None)
        self.assertFalse(block.any())

    def test_exit_stops_and_closes_stream(self):
        output = self.output()
        with patch('tone.time.sleep'):
            output.close()
        self.assertFalse(output.request[0])
        output.stream.stop.assert_called_once()
        output.stream.close.assert_called_once()

    def test_frequency_changes_preserve_phase_and_reach_selected_pitch(self):
        tone = SineTone(48000)
        tone.render(1111, True)
        phase = tone.phase
        transition = tone.render(512, True, 800)
        self.assertAlmostEqual(float(transition[0]), math.sin(phase) * 0.08, places=6)
        samples = tone.render(48000, True, 800)
        self.assertEqual(np.argmax(np.abs(np.fft.rfft(samples))), 800)

    def test_slider_updates_audio_without_enabling_it(self):
        from controls import FrequencySlider, SLIDER_RIGHT
        output = self.output()
        slider = FrequencySlider(on_change=output.set_frequency)
        slider.set_from_x(SLIDER_RIGHT)
        self.assertEqual(output.requested_frequency, 20000)
        block = np.zeros((1024, 2), dtype=np.float32)
        output._callback(block, 1024, None, None)
        self.assertFalse(block.any())

    def test_mouse_drag_changes_pitch_and_clamps_at_endpoints(self):
        import cv2
        from controls import FrequencySlider, SLIDER_LEFT, SLIDER_RIGHT, SLIDER_Y
        changed = []
        slider = FrequencySlider(on_change=changed.append)
        slider.mouse(cv2.EVENT_LBUTTONDOWN, slider.position, SLIDER_Y, 1, None)
        slider.mouse(cv2.EVENT_MOUSEMOVE, SLIDER_RIGHT + 80, SLIDER_Y, 1, None)
        self.assertEqual(slider.frequency, 20000)
        slider.mouse(cv2.EVENT_MOUSEMOVE, SLIDER_LEFT - 80, SLIDER_Y, 1, None)
        self.assertEqual(slider.frequency, 20)
        slider.mouse(cv2.EVENT_LBUTTONUP, SLIDER_LEFT, SLIDER_Y, 0, None)
        slider.mouse(cv2.EVENT_MOUSEMOVE, SLIDER_RIGHT, SLIDER_Y, 0, None)
        self.assertEqual(slider.frequency, 20)
        self.assertEqual(changed[-2:], [20000, 20])

    def test_amplitude_scales_with_proximity_without_changing_pitch(self):
        for level in (0.1 / 3, 1 / 3, 2 / 3, 1):
            tone = SineTone(48000, volume=0.3, frequency=400)
            tone.render(4800, level)
            samples = tone.render(48000, level)
            self.assertAlmostEqual(float(np.abs(samples).max()), 0.3 * level, places=6)
            self.assertEqual(np.argmax(np.abs(np.fft.rfft(samples))), 400)

    def test_output_uses_fractional_gain_and_absence_overrides_it(self):
        output = self.output()
        block = np.zeros((2048, 2), dtype=np.float32)
        with patch('tone.time.monotonic', return_value=10):
            output.update(3, level=0.25)
            output._callback(block, 2048, None, None)
            self.assertAlmostEqual(float(np.abs(block).max()), 0.08 * 0.25, places=6)
            output.update(0, level=1)
            output._callback(block, 2048, None, None)
            output._callback(block, 2048, None, None)
            self.assertFalse(block.any())


if __name__ == '__main__':
    unittest.main()
