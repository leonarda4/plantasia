import unittest

import numpy as np

from motion import Person
from proximity import ProximityMeter, TargetBox


class ProximityTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((101, 101, 3), dtype=np.uint8)
        self.box = TargetBox(0.4, 0.4, 0.6, 0.6)

    def person(self, *points):
        mask = np.zeros(self.frame.shape[:2], dtype=bool)
        for x, y in points:
            mask[y, x] = True
        # Deliberately misleading rectangle: scoring must use actual body pixels.
        return Person((0, 0, 100, 100), mask)

    def reading(self, people):
        return ProximityMeter().update(self.frame, people, 0, self.box)

    def test_edge_midway_and_contact_follow_one_third_rule(self):
        for points, share in ((((0, 50),), 0.1), (((20, 50),), 0.55), (((50, 50),), 1.0)):
            reading = self.reading([self.person(*points)])
            self.assertAlmostEqual(reading.target, share / 3)

    def test_every_edge_is_ten_percent_even_with_off_center_target(self):
        box = TargetBox(0.2, 0.3, 0.4, 0.7)
        for point in ((0, 50), (100, 50), (30, 0), (30, 100), (0, 0), (100, 100)):
            reading = ProximityMeter().update(self.frame, [self.person(point)], 0, box)
            self.assertAlmostEqual(reading.target, 0.1 / 3)

    def test_one_body_pixel_in_target_is_enough(self):
        reading = self.reading([self.person((0, 30), (0, 70), (50, 50))])
        self.assertAlmostEqual(reading.target, 1 / 3)
        self.assertTrue(reading.contributions[0].touching)

    def test_box_overlap_and_empty_space_between_limbs_are_not_contact(self):
        reading = self.reading([self.person((10, 10), (90, 10), (90, 90), (10, 90))])
        self.assertFalse(reading.contributions[0].touching)
        self.assertLess(reading.target, 1 / 3)

    def test_three_overlapping_people_reach_full_output_and_stillness_keeps_it(self):
        meter = ProximityMeter()
        for i in range(101):
            reading = meter.update(self.frame, [self.person((50, 50))] * 3, i / 10, self.box)
        self.assertEqual(reading.target, 1)
        self.assertAlmostEqual(reading.level, 1, places=6)

    def test_only_three_strongest_contributions_count_in_any_order(self):
        people = [self.person((0, 50)), self.person((20, 50)), self.person((50, 50)), self.person((100, 50))]
        for ordered in (people, list(reversed(people))):
            reading = self.reading(ordered)
            self.assertEqual(reading.people, 4)
            self.assertEqual(sum(c.counted for c in reading.contributions), 3)
            self.assertAlmostEqual(reading.target, (0.1 + 0.55 + 1) / 3)
        self.assertEqual(self.reading([self.person((50, 50))] * 7).target, 1)

    def test_target_is_required_and_clearing_or_empty_scene_silences_immediately(self):
        for reset_people, reset_box in (([], self.box), ([self.person((50, 50))], None)):
            meter = ProximityMeter()
            people = [self.person((50, 50))] * 3
            self.assertEqual(meter.update(self.frame, people, 0).level, 0)
            meter.update(self.frame, people, 1, self.box)
            self.assertGreater(meter.update(self.frame, people, 2, self.box).level, 0)
            reading = meter.update(self.frame, reset_people, 3, reset_box)
            self.assertEqual(reading.level, 0)
            self.assertEqual(reading.target, 0)

    def test_missing_body_cannot_trigger_overlap(self):
        for mask in (None, np.zeros((101, 101), dtype=bool), np.ones((10, 10), dtype=bool)):
            reading = self.reading([Person((40, 40, 60, 60), mask)])
            self.assertFalse(reading.contributions[0].measured)
            self.assertFalse(reading.contributions[0].touching)
            self.assertAlmostEqual(reading.target, 0.1 / 3)

    def test_normalized_target_survives_resolution_change(self):
        small = self.reading([self.person((20, 50))])
        frame = np.zeros((201, 201, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=bool)
        mask[100, 40] = True
        large = ProximityMeter().update(frame, [Person((0, 0, 200, 200), mask)], 0, self.box)
        self.assertAlmostEqual(small.target, large.target)

    def test_recalibrating_does_not_keep_previous_output(self):
        meter = ProximityMeter()
        people = [self.person((50, 50))] * 3
        meter.update(self.frame, people, 0, self.box)
        self.assertGreater(meter.update(self.frame, people, 1, self.box).level, 0)
        reading = meter.update(self.frame, people, 2, TargetBox(0.1, 0.1, 0.2, 0.2))
        self.assertEqual(reading.level, 0)

    def test_invalid_boxes_are_rejected(self):
        for values in ((0.5, 0, 0.4, 1), (-0.1, 0, 0.5, 1), (0, 0, float('nan'), 1)):
            with self.assertRaises(ValueError):
                TargetBox(*values)


if __name__ == '__main__':
    unittest.main()
