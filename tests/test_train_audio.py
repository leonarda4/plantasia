import unittest

import numpy as np

from tone import SineTone, TrainTone
import test_tone


class TrainAudioTests(unittest.TestCase):
    def test_defaults_are_sixty_hz_ten_seconds_with_silent_endpoints(self):
        tone = TrainTone(48000)
        tone.trigger()
        samples = tone.render(480000)
        self.assertEqual(samples[0], 0)
        self.assertEqual(samples[-1], 0)
        self.assertEqual(np.argmax(np.abs(np.fft.rfft(samples[48000:96000]))), 60)
        self.assertAlmostEqual(float(np.abs(samples).max()), 0.08, places=6)
        self.assertFalse(tone.render(1000).any())

    def test_fades_and_duration_are_independent_of_audio_block_sizes(self):
        split, whole = TrainTone(48000, duration=0.25), TrainTone(48000, duration=0.25)
        split.trigger()
        whole.trigger()
        samples = np.concatenate([split.render(n) for n in (127, 512, 4000, 9000)])
        expected = whole.render(len(samples))
        np.testing.assert_allclose(samples, expected, atol=1e-7)
        self.assertFalse(samples[12000:].any())
        self.assertLess(float(np.abs(np.diff(samples)).max()), 0.001)

    def test_overlapping_events_extend_sound_without_increasing_train_gain(self):
        tone = TrainTone(48000, duration=1, amplitude=0.2)
        tone.trigger()
        tone.render(24000)
        tone.trigger()
        samples = tone.render(48000)
        self.assertAlmostEqual(float(np.abs(samples).max()), 0.2, places=6)
        self.assertTrue(samples[30000:35000].any())
        self.assertFalse(tone.render(1000).any())

    def test_disabling_train_fades_and_leaves_people_tone_intact(self):
        output = test_tone.ToneTests().output()
        output.configure_train(60, 10, 0.1)
        output.trigger_train()
        output.update(1, level=0.5)
        block = np.zeros((4800, 2), dtype=np.float32)
        output._callback(block, 4800, None, None)
        output.cancel_train()
        output._callback(block, 4800, None, None)
        self.assertFalse(output.train.pulses)
        self.assertGreater(float(np.abs(block[-1000:]).max()), 0.039)

    def test_mixed_frequencies_and_train_survives_people_mute_and_stale_camera(self):
        output = test_tone.ToneTests().output()
        output.configure_train(60, 10, 0.12)
        output.trigger_train()
        output.update(3, level=0.5)
        block = np.zeros((4800, 2), dtype=np.float32)
        output._callback(block, 4800, None, None)
        block = np.zeros((48000, 2), dtype=np.float32)
        output._callback(block, 48000, None, None)
        spectrum = np.abs(np.fft.rfft(block[:, 0])) * 2 / 48000
        self.assertAlmostEqual(spectrum[60], 0.12, places=5)
        self.assertAlmostEqual(spectrum[250], 0.04, places=5)
        np.testing.assert_array_equal(block[:, 0], block[:, 1])
        output.update(0, muted=True)
        output.request = (0.0, 0.0)  # Camera watchdog expired as well.
        output._callback(block, 48000, None, None)
        output._callback(block, 48000, None, None)
        spectrum = np.abs(np.fft.rfft(block[:, 0])) * 2 / 48000
        self.assertAlmostEqual(spectrum[60], 0.12, places=5)
        self.assertLess(spectrum[250], 1e-6)

    def test_mixer_bounds_extreme_configurations(self):
        output = test_tone.ToneTests().output()
        output.tone = SineTone(48000, volume=1)
        output.configure_train(60, 10, 1)
        output.trigger_train()
        output.update(3)
        block = np.zeros((4800, 2), dtype=np.float32)
        output._callback(block, 4800, None, None)
        self.assertLessEqual(float(np.abs(block).max()), 1)


if __name__ == '__main__':
    unittest.main()
