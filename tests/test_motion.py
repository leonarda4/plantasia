import unittest
from types import SimpleNamespace
import numpy as np
from detector import people_from_landmarks
from motion import MotionMeter


class MotionTests(unittest.TestCase):
    def frame(self, offset=0, moving=True):
        frame = np.full((180, 320, 3), 30, dtype=np.uint8)
        if moving:
            frame[40:140, 30 + offset:80 + offset] = 220
        return frame

    def run_scene(self, step, count=2):
        meter = MotionMeter()
        for i in range(21):
            reading = meter.update(self.frame(i * step), count, i / 10)
        return meter, reading

    def test_stationary_people_do_not_generate_vibration(self):
        self.assertEqual(self.run_scene(0, count=10)[1].level, 0)

    def test_faster_movement_increases_output(self):
        self.assertLess(self.run_scene(1)[1].level, self.run_scene(4)[1].level)

    def test_motion_without_people_is_muted(self):
        reading = self.run_scene(4, count=0)[1]
        self.assertGreater(reading.motion, 0)
        self.assertEqual(reading.level, 0)

    def test_last_person_leaving_stops_immediately(self):
        meter, moving = self.run_scene(4)
        self.assertGreater(moving.level, 0)
        self.assertEqual(meter.update(self.frame(84), 0, 2.1).level, 0)

    def test_person_count_is_only_a_presence_gate(self):
        self.assertEqual(self.run_scene(4, 1)[1].level, self.run_scene(4, 10)[1].level)

    def test_motion_anywhere_in_frame_counts(self):
        meter = MotionMeter()
        frame = self.frame(moving=False)
        meter.update(frame, 3, 0)
        frame[10:60, 260:310] = 220
        self.assertGreater(meter.update(frame, 3, 0.1).motion, 0)

    def test_output_falls_after_movement_stops(self):
        meter, moving = self.run_scene(4)
        for i in range(1, 31):
            still = meter.update(self.frame(80), 2, 2 + i / 10)
        self.assertEqual(still.motion, 0)
        self.assertLess(still.level, moving.level / 20)

    def test_uniform_light_change_is_suppressed(self):
        meter = MotionMeter()
        meter.update(self.frame(), 1, 0)
        reading = meter.update(self.frame() + 15, 1, 0.1)
        self.assertEqual(reading.motion, 0)

    def test_first_frame_and_long_gap_have_no_motion_spike(self):
        meter = MotionMeter()
        self.assertEqual(meter.update(self.frame(), 1, 0).level, 0)
        self.assertEqual(meter.update(self.frame(100), 1, 2).level, 0)

    def test_output_is_bounded(self):
        meter = MotionMeter(full_motion=0.0001)
        meter.update(self.frame(), 1, 0)
        reading = meter.update(self.frame(100), 1, 0.1)
        self.assertEqual(reading.motion, 1)
        self.assertTrue(0 <= reading.level <= 1)

    def test_all_poses_are_counted(self):
        poses = [[SimpleNamespace(x=x, y=0.5, visibility=1, presence=1)]
                 for x in (0.1, 0.4, 0.8)]
        people = people_from_landmarks(poses, 320, 180)
        self.assertEqual(len(people), 3)
        self.assertEqual(people[2].box[0], 256)

    def test_empty_detection_is_empty(self):
        self.assertEqual(people_from_landmarks([], 320, 180), [])

    def test_three_people_is_full_scale_in_people_mode(self):
        for count, expected in ((0, 0), (1, 1/3), (2, 2/3), (3, 1), (7, 1)):
            meter = MotionMeter(intensity="people", people_max=3)
            for i in range(61):
                reading = meter.update(self.frame(), count, i / 10)
            self.assertAlmostEqual(reading.target, expected)
            self.assertAlmostEqual(reading.level, expected, places=4)
            self.assertEqual(reading.motion, 0)
            self.assertEqual(reading.people, count)

    def test_people_mode_ignores_image_motion_and_stops_on_empty(self):
        meter = MotionMeter(intensity="people", people_max=3)
        meter.update(self.frame(), 2, 0)
        reading = meter.update(self.frame(100), 2, 0.1)
        self.assertGreater(reading.motion, 0)
        self.assertAlmostEqual(reading.target, 2/3)
        self.assertEqual(meter.update(self.frame(150), 0, 0.2).level, 0)

    def test_people_full_scale_is_configurable(self):
        meter = MotionMeter(intensity="people", people_max=5)
        reading = meter.update(self.frame(), 3, 0)
        self.assertEqual(reading.target, 0.6)


if __name__ == '__main__':
    unittest.main()
