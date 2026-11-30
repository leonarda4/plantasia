"""Offline Zürich Tiefenbrunnen scheduling, independent of the camera loop."""
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import threading
import time
import uuid
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Zurich")
DEFAULT_TIMETABLE = Path(__file__).parent / "data" / "tiefenbrunnen_2026-11-30_2026-12-03.json"
DEFAULT_LOG = Path(__file__).parent / ".runtime" / "train-events.jsonl"


def local_now():
    return datetime.now(TZ)


@dataclass(frozen=True)
class TrainEvent:
    id: str
    arrival: datetime
    line: str
    destination: str

    def record(self):
        return {"id": self.id, "arrival": self.arrival.isoformat(),
                "line": self.line, "destination": self.destination}


def load_timetable(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("timezone") != "Europe/Zurich":
        raise ValueError("Train timetable must use schema 1 and Europe/Zurich")
    events, ids = [], set()
    for row in data["events"]:
        arrival = datetime.fromisoformat(row["arrival"])
        if arrival.tzinfo is None:
            raise ValueError("Train arrivals must include a UTC offset")
        arrival = arrival.astimezone(TZ)
        if arrival.date().isoformat() != row["date"] or arrival.strftime("%H:%M:%S") != row["time"]:
            raise ValueError("Train arrival date/time disagrees with its timestamp")
        if not row["id"] or row["id"] in ids or not row["line"] or not row["destination"]:
            raise ValueError("Train events require unique IDs, lines and destinations")
        ids.add(row["id"])
        events.append(TrainEvent(row["id"], arrival, row["line"], row["destination"]))
    counts = dict(Counter(event.arrival.date().isoformat() for event in events))
    if not events or set(counts) != set(data["dates"]) or counts != data["counts_by_date"]:
        raise ValueError("Train timetable date coverage/counts do not match its events")
    return sorted(events, key=lambda e: (e.arrival.timestamp(), e.id))


class ArrivalSchedule:
    """Forward-only cursor: no startup backlog or replay after clock rollback."""
    def __init__(self, events, started_at, already_fired=(), max_lateness=2.0):
        if started_at.tzinfo is None:
            raise ValueError("Scheduler needs timezone-aware time")
        self.events = sorted((e for e in events if e.id not in already_fired),
                             key=lambda e: (e.arrival.timestamp(), e.id))
        self.timestamps = [e.arrival.timestamp() for e in self.events]
        self.index = bisect_right(self.timestamps, started_at.timestamp())
        self.max_lateness = max_lateness

    @property
    def next_event(self):
        return self.events[self.index] if self.index < len(self.events) else None

    def advance(self, now, enabled=True):
        if now.tzinfo is None:
            raise ValueError("Scheduler needs timezone-aware time")
        timestamp = now.timestamp()
        due, skipped = [], []
        while self.next_event and self.timestamps[self.index] <= timestamp:
            event = self.next_event
            late = timestamp - self.timestamps[self.index]
            self.index += 1
            if enabled and late <= self.max_lateness:
                due.append(event)
            else:
                skipped.append((event, "disabled" if not enabled else "late_after_pause"))
        return due, skipped


class TrainService:
    def __init__(self, timetable=DEFAULT_TIMETABLE, log_path=DEFAULT_LOG, audio=None,
                 frequency=60, duration=10, amplitude=0.08, now=local_now):
        self.now = now
        self.audio = audio
        self.frequency, self.duration, self.amplitude = frequency, duration, amplitude
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        fired = set()
        if self.log_path.exists():
            content = self.log_path.read_text(encoding="utf-8")
            for line in content.splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    # An interrupted final write must not conceal later valid records.
                    continue
                if record.get("event") == "train_triggered" and record.get("source") == "schedule":
                    fired.add(record["id"])
            if content and not content.endswith("\n"):
                with self.log_path.open("a", encoding="utf-8") as file:
                    file.write("\n")
        self.schedule = ArrivalSchedule(load_timetable(timetable), now(), fired)
        self.enabled = True
        self.error = None
        self.active_until = 0.0
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.last_next_id = object()
        self.last_report = -math.inf

    def _log(self, record, persist=True):
        record = {"logged_at": self.now().astimezone(TZ).isoformat(), **record}
        encoded = json.dumps(record, ensure_ascii=False)
        if persist:
            # Persist the claim before requesting audio, including across app restarts.
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(encoded + "\n")
        print("[train] " + encoded, file=sys.stderr, flush=True)

    def _trigger(self, event, source):
        self._log({"event": "train_triggered", "source": source, **event.record(),
                   "frequency_hz": self.frequency, "duration_seconds": self.duration,
                   "amplitude": self.amplitude, "audio_requested": self.audio is not None and self.amplitude > 0})
        if self.audio is not None:
            self.audio.trigger_train()
        self.active_until = max(self.active_until, time.monotonic() + self.duration)

    def tick(self):
        with self.lock:
            now = self.now()
            due, skipped = self.schedule.advance(now, self.enabled)
            for event, reason in skipped:
                self._log({"event": "train_skipped", "reason": reason, **event.record()})
            for event in due:
                self._trigger(event, "schedule")
            upcoming = self.schedule.next_event
            next_id = upcoming.id if upcoming else None
            if next_id != self.last_next_id or time.monotonic() - self.last_report >= 30:
                self._log({"event": "train_next", "enabled": self.enabled,
                           "next": upcoming.record() if upcoming else None,
                           "countdown_seconds": max(0, math.ceil((upcoming.arrival - now).total_seconds())) if upcoming else None},
                          persist=False)
                self.last_next_id, self.last_report = next_id, time.monotonic()

    def _fail(self, error):
        self.error = str(error)
        self.enabled = False
        self.active_until = 0
        if self.audio is not None:
            self.audio.cancel_train()
        print(f"[train] ERROR: train layer disabled: {error}", file=sys.stderr, flush=True)

    def _run(self):
        while not self.stop.is_set():
            try:
                self.tick()
            except Exception as error:
                with self.lock:
                    self._fail(error)
                return
            self.stop.wait(0.1)

    def start(self):
        if self.thread is not None:
            raise RuntimeError("Train scheduler already started")
        self.thread = threading.Thread(target=self._run, name="train-scheduler", daemon=True)
        self.thread.start()

    def manual_trigger(self):
        with self.lock:
            if not self.enabled or self.error:
                return False
            try:
                self._trigger(TrainEvent("manual-" + uuid.uuid4().hex, self.now(), "TEST", "Manual train sound"), "manual")
                return True
            except Exception as error:
                self._fail(error)
                return False

    def set_enabled(self, enabled):
        with self.lock:
            if self.error:
                return
            try:
                # Consume elapsed events while disabled, so re-enabling has no backlog.
                _, skipped = self.schedule.advance(self.now(), enabled=False)
                for event, reason in skipped:
                    self._log({"event": "train_skipped", "reason": reason, **event.record()})
                self.enabled = bool(enabled)
                if not self.enabled:
                    self.active_until = 0
                    if self.audio is not None:
                        self.audio.cancel_train()
                self._log({"event": "train_enabled", "enabled": self.enabled})
            except Exception as error:
                self._fail(error)

    def status(self):
        with self.lock:
            upcoming = self.schedule.next_event
            return {"enabled": self.enabled, "active": self.enabled and time.monotonic() < self.active_until,
                    "audio_enabled": self.audio is not None and self.amplitude > 0,
                    "frequency_hz": self.frequency, "duration_seconds": self.duration,
                    "error": self.error, "next": upcoming.record() if upcoming else None,
                    "countdown_seconds": max(0, math.ceil((upcoming.arrival - self.now()).total_seconds())) if upcoming else None}

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        with self.lock:
            self.enabled = False
            if self.audio is not None:
                self.audio.cancel_train()
