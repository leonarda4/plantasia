"""Build the installation's offline arrival schedule from the pinned official GTFS ZIP.

Uses only the standard library. Large files are streamed, never extracted to disk.
"""
import argparse
from collections import Counter
import csv
from datetime import date, datetime, time, timedelta
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile
from zoneinfo import ZoneInfo

ARCHIVE_NAME = "GTFS_FP2026_20261125.zip"
SOURCE_URL = ("https://data.opentransportdata.swiss/dataset/3d2c18f9-9ef1-463f-a249-5c67604efd74/"
              "resource/1567c1ba-c02e-4b94-a15f-865540b16ecd/download/gtfs_fp2026_20261125.zip")
DEFAULT_OUTPUT = Path(__file__).parent / "data" / "tiefenbrunnen_2026-11-30_2026-12-03.json"
STATION = "Zürich Tiefenbrunnen"
TZ = ZoneInfo("Europe/Zurich")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def rows(archive, name):
    if name not in archive.namelist():
        return
    with archive.open(name) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as text:
        yield from csv.DictReader(text)


def days(first, last):
    for offset in range((last - first).days + 1):
        yield first + timedelta(days=offset)


def seconds(value):
    h, m, s = map(int, value.split(":"))
    if h < 0 or not 0 <= m < 60 or not 0 <= s < 60:
        raise ValueError(f"Invalid GTFS time: {value}")
    return h * 3600 + m * 60 + s


def arrival_datetime(service_day, value, agency_timezone="Europe/Zurich"):
    # GTFS times use service-day noon minus 12 elapsed hours, including DST days.
    noon = datetime.combine(service_day, time(12), ZoneInfo(agency_timezone))
    return datetime.fromtimestamp(noon.timestamp() - 43200 + seconds(value), TZ)


def active_services(archive, service_ids, service_days):
    active = {day: set() for day in service_days}
    changes = {day.isoformat(): {"added": 0, "removed": 0} for day in service_days}
    if not {"calendar.txt", "calendar_dates.txt"}.intersection(archive.namelist()):
        raise ValueError("GTFS has neither calendar.txt nor calendar_dates.txt")
    for row in rows(archive, "calendar.txt"):
        if row["service_id"] not in service_ids:
            continue
        for day in service_days:
            if row["start_date"] <= day.strftime("%Y%m%d") <= row["end_date"] and row[WEEKDAYS[day.weekday()]] == "1":
                active[day].add(row["service_id"])
    date_keys = {day.strftime("%Y%m%d"): day for day in service_days}
    for row in rows(archive, "calendar_dates.txt"):
        if row["service_id"] not in service_ids or row["date"] not in date_keys:
            continue
        day = date_keys[row["date"]]
        if row["exception_type"] == "1":
            active[day].add(row["service_id"])
            changes[day.isoformat()]["added"] += 1
        elif row["exception_type"] == "2":
            active[day].discard(row["service_id"])
            changes[day.isoformat()]["removed"] += 1
        else:
            raise ValueError(f"Unknown calendar exception: {row}")
    return active, changes


def extract(archive_path, first, last, progress=lambda message: None):
    if first > last:
        raise ValueError("Start date must be on or before end date")
    with zipfile.ZipFile(archive_path) as archive:
        for name in ("stops.txt", "routes.txt", "trips.txt", "stop_times.txt", "agency.txt"):
            if name not in archive.namelist():
                raise ValueError(f"GTFS is missing {name}")
        stops = {r["stop_id"]: r for r in rows(archive, "stops.txt")}
        station_ids = {key for key, r in stops.items() if r["stop_name"] == STATION}
        if not station_ids:
            raise ValueError(f"Station not found: {STATION}")
        while True:
            children = {key for key, r in stops.items() if r.get("parent_station") in station_ids}
            if children <= station_ids:
                break
            station_ids.update(children)
        routes = {r["route_id"]: r for r in rows(archive, "routes.txt")
                  if re.fullmatch(r"SN?\d+", r["route_short_name"].replace(" ", "").upper())
                  and (r["route_type"] == "2" or 100 <= int(r["route_type"]) < 200)}
        agencies = {r["agency_id"]: r for r in rows(archive, "agency.txt")}
        progress("Scanning station stop times (streaming the large file)...")
        calls = [r for r in rows(archive, "stop_times.txt") if r["stop_id"] in station_ids]
        ids = {r["trip_id"] for r in calls}
        trips = {r["trip_id"]: r for r in rows(archive, "trips.txt")
                 if r["trip_id"] in ids and r["route_id"] in routes}
        calls = [r for r in calls if r["trip_id"] in trips]
        if not calls or any(not r["arrival_time"] for r in calls):
            raise ValueError("No station S-Bahn arrivals, or an arrival has no explicit time")
        # Include the preceding service days that can spill into the requested dates.
        rollover = max(seconds(r["arrival_time"]) // 86400 for r in calls)
        service_days = list(days(first - timedelta(days=rollover), last))
        progress("Applying weekday calendars and added/removed date exceptions...")
        active, changes = active_services(archive, {r["service_id"] for r in trips.values()}, service_days)
        relevant = set().union(*active.values())
        trips = {key: r for key, r in trips.items() if r["service_id"] in relevant}
        calls = [r for r in calls if r["trip_id"] in trips]
        for r in rows(archive, "frequencies.txt"):
            if r["trip_id"] in trips:
                raise ValueError("Station has headway-based trips; exact arrival extraction is required")
        # Find true origins/termini even if stop_times rows are not in trip order.
        # This excludes departures that originate here from the arrival list.
        progress("Checking trip origins and destinations...")
        bounds = {}
        for r in rows(archive, "stop_times.txt"):
            trip_id = r["trip_id"]
            if trip_id not in trips:
                continue
            sequence = int(r["stop_sequence"])
            low, high, destination = bounds.get(trip_id, (sequence, -1, ""))
            bounds[trip_id] = (min(low, sequence), max(high, sequence),
                               r["stop_id"] if sequence > high else destination)
        events = {}
        for call in calls:
            trip = trips[call["trip_id"]]
            if int(call["stop_sequence"]) == bounds[call["trip_id"]][0] or call.get("drop_off_type") == "1":
                continue
            route = routes[trip["route_id"]]
            agency = agencies[route["agency_id"]]
            destination = (call.get("stop_headsign") or trip.get("trip_headsign") or
                           stops[bounds[call["trip_id"]][2]]["stop_name"])
            for service_day in service_days:
                if trip["service_id"] not in active[service_day]:
                    continue
                arrival = arrival_datetime(service_day, call["arrival_time"], agency["agency_timezone"])
                if not first <= arrival.date() <= last:
                    continue
                identity = f"{service_day.isoformat()}|{call['trip_id']}|{call['stop_sequence']}"
                event_id = "tiefenbrunnen-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
                event = {"id": event_id, "date": arrival.date().isoformat(), "time": arrival.strftime("%H:%M:%S"),
                         "arrival": arrival.isoformat(), "line": route["route_short_name"],
                         "destination": destination, "direction_id": trip.get("direction_id", ""),
                         "platform": stops[call["stop_id"]].get("platform_code", ""),
                         "service_date": service_day.isoformat(), "service_id": trip["service_id"],
                         "gtfs_arrival_time": call["arrival_time"], "trip_id": call["trip_id"],
                         "route_id": trip["route_id"], "stop_id": call["stop_id"],
                         "stop_sequence": int(call["stop_sequence"])}
                if event_id in events and events[event_id] != event:
                    raise ValueError(f"Conflicting duplicate event: {event_id}")
                events[event_id] = event
        events = sorted(events.values(), key=lambda r: (r["arrival"], r["id"]))
        dates = [day.isoformat() for day in days(first, last)]
        counts = {day: sum(e["date"] == day for e in events) for day in dates}
        if any(count == 0 for count in counts.values()):
            raise ValueError(f"Missing requested date coverage: {counts}")
        digest = hashlib.sha256()
        with Path(archive_path).open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return {"schema_version": 1, "station": STATION, "timezone": "Europe/Zurich",
                "source": {"archive": Path(archive_path).name, "url": SOURCE_URL,
                           "sha256": digest.hexdigest()}, "dates": dates, "counts_by_date": counts,
                "counts_by_line": dict(sorted(Counter(e["line"] for e in events).items())),
                "calendar_exceptions": changes,
                "station_stop_ids": sorted(station_ids), "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help=f"Downloaded {ARCHIVE_NAME}")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 11, 30))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 3))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.archive.name.lower() != ARCHIVE_NAME.lower():
        parser.error(f"Use the pinned source archive {ARCHIVE_NAME}")
    data = extract(args.archive, args.start, args.end, lambda message: print(message, file=sys.stderr, flush=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "events": len(data["events"]),
                      "counts_by_date": data["counts_by_date"], "counts_by_line": data["counts_by_line"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
