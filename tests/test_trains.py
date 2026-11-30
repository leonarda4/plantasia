import contextlib
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

from trains import ArrivalSchedule, DEFAULT_TIMETABLE, TrainEvent, TrainService, TZ, load_timetable


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 12, 3, 12, 0, tzinfo=TZ)

    def event(self, seconds, id='train-1'):
        return TrainEvent(id, self.start + timedelta(seconds=seconds), 'S6', 'Baden')

    def test_startup_skips_past_events_and_exact_start_time(self):
        future = self.event(10, 'future')
        schedule = ArrivalSchedule([self.event(-10), self.event(0, 'now'), future], self.start)
        self.assertEqual(schedule.next_event, future)
        self.assertEqual(schedule.advance(self.start)[0], [])

    def test_once_only_even_after_clock_rolls_back(self):
        schedule = ArrivalSchedule([self.event(1)], self.start)
        now = self.start + timedelta(seconds=1)
        self.assertEqual(len(schedule.advance(now)[0]), 1)
        self.assertEqual(schedule.advance(now)[0], [])
        schedule.advance(self.start - timedelta(hours=1))
        self.assertEqual(schedule.advance(now)[0], [])

    def test_distinct_trains_at_same_time_both_trigger(self):
        schedule = ArrivalSchedule([self.event(1, 'a'), self.event(1, 'b')], self.start)
        due, skipped = schedule.advance(self.start + timedelta(seconds=1.1))
        self.assertEqual({e.id for e in due}, {'a', 'b'})
        self.assertFalse(skipped)

    def test_disabled_and_sleep_backlogs_are_consumed(self):
        schedule = ArrivalSchedule([self.event(1, 'disabled'), self.event(2, 'late'), self.event(20, 'next')], self.start)
        due, skipped = schedule.advance(self.start + timedelta(seconds=1), enabled=False)
        self.assertFalse(due)
        self.assertEqual(skipped[0][1], 'disabled')
        due, skipped = schedule.advance(self.start + timedelta(seconds=10))
        self.assertFalse(due)
        self.assertEqual(skipped[0][1], 'late_after_pause')
        self.assertEqual(schedule.next_event.id, 'next')

    def test_previous_run_ids_are_not_replayed(self):
        schedule = ArrivalSchedule([self.event(1), self.event(2, 'new')], self.start, {'train-1'})
        self.assertEqual(schedule.next_event.id, 'new')

    def test_shipped_timetable_has_four_dates_both_lines_and_directions(self):
        data = json.loads(DEFAULT_TIMETABLE.read_text())
        events = load_timetable(DEFAULT_TIMETABLE)
        self.assertEqual(len(events), 620)
        self.assertEqual(len({event.id for event in events}), 620)
        self.assertEqual(data['dates'], ['2026-11-30', '2026-12-01', '2026-12-02', '2026-12-03'])
        self.assertEqual(data['source']['archive'], 'GTFS_FP2026_20261125.zip')
        for day in data['dates']:
            rows = [e for e in data['events'] if e['date'] == day]
            self.assertEqual(len(rows), 155)
            self.assertEqual({(e['line'], e['direction_id']) for e in rows},
                             {('S6', '0'), ('S6', '1'), ('S16', '0'), ('S16', '1')})
            self.assertEqual(sum(e['service_date'] != day for e in rows), 5)


class ServiceTests(unittest.TestCase):
    def test_manual_trigger_toggle_and_persistent_scheduled_log(self):
        first = load_timetable(DEFAULT_TIMETABLE)[0]
        now = [first.arrival - timedelta(seconds=1)]
        audio = Mock()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stderr(io.StringIO()):
            path = Path(directory) / 'events.jsonl'
            service = TrainService(log_path=path, audio=audio, now=lambda: now[0])
            service.tick()
            self.assertEqual(service.status()['countdown_seconds'], 1)
            service.manual_trigger()
            now[0] = first.arrival
            service.tick()
            service.tick()
            self.assertEqual(audio.trigger_train.call_count, 2)  # One manual and one arrival.
            service.set_enabled(False)
            self.assertFalse(service.manual_trigger())
            audio.cancel_train.assert_called()
            service.close()
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(sum(r.get('source') == 'schedule' for r in records), 1)
            # Restart with a backwards wall clock; the persisted ID still prevents replay.
            now[0] = first.arrival - timedelta(seconds=1)
            restarted = TrainService(log_path=path, audio=audio, now=lambda: now[0])
            now[0] = first.arrival
            restarted.tick()
            self.assertEqual(audio.trigger_train.call_count, 2)
            restarted.close()

    def test_scheduler_runs_without_any_camera_or_main_loop_updates(self):
        first = load_timetable(DEFAULT_TIMETABLE)[0]
        fired = threading.Event()
        audio = Mock()
        audio.trigger_train.side_effect = fired.set
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stderr(io.StringIO()):
            start = time.monotonic()
            service = TrainService(log_path=Path(directory) / 'events.jsonl', audio=audio,
                                   now=lambda: first.arrival + timedelta(seconds=time.monotonic() - start - 0.15))
            service.start()
            try:
                self.assertTrue(fired.wait(2))
            finally:
                service.close()
            self.assertFalse(service.thread.is_alive())
            audio.trigger_train.assert_called_once()

    def test_reenabling_does_not_replay_events_missed_while_disabled(self):
        first = load_timetable(DEFAULT_TIMETABLE)[0]
        now = [first.arrival - timedelta(seconds=1)]
        audio = Mock()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stderr(io.StringIO()):
            service = TrainService(log_path=Path(directory) / 'events.jsonl', audio=audio, now=lambda: now[0])
            service.set_enabled(False)
            now[0] = first.arrival + timedelta(seconds=0.1)
            service.set_enabled(True)
            service.tick()
            audio.trigger_train.assert_not_called()
            service.close()

    def test_audio_failure_disables_only_train_service(self):
        first = load_timetable(DEFAULT_TIMETABLE)[0]
        audio = Mock()
        audio.trigger_train.side_effect = RuntimeError('speaker stopped')
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stderr(io.StringIO()):
            service = TrainService(log_path=Path(directory) / 'events.jsonl', audio=audio,
                                   now=lambda: first.arrival - timedelta(seconds=1))
            self.assertFalse(service.manual_trigger())
            self.assertFalse(service.status()['enabled'])
            self.assertIn('speaker stopped', service.status()['error'])
            service.close()


if __name__ == '__main__':
    unittest.main()
