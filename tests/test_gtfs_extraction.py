import csv
from datetime import date
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from extract_train_timetable import STATION, arrival_datetime, extract


class ExtractionTests(unittest.TestCase):
    def fixture(self, path, exceptions_only=False):
        tables = {}
        tables['agency.txt'] = (["agency_id", "agency_timezone"], [['a', 'Europe/Zurich']])
        tables['stops.txt'] = (["stop_id", "stop_name", "parent_station", "location_type", "platform_code"], [
            ['station', STATION, '', '1', ''], ['p1', STATION, 'station', '', '1'],
            ['p2', 'Platform two', 'station', '', '2'], ['away', 'Elsewhere', '', '', ''],
            ['bus', STATION + ', Bahnhof', '', '', '']])
        tables['routes.txt'] = (["route_id", "route_short_name", "route_type", "agency_id"], [
            ['s', 'S6', '109', 'a'], ['tram', 'S99', '0', 'a'], ['ic', 'IC1', '101', 'a']])
        trip_rows, call_rows = [], []
        def trip(id, service='daily', at='12:00:00', route='s', platform='p1', origin=False, drop='0', headsign='Baden', direction='0'):
            trip_rows.append([route, service, id, headsign, direction])
            call_rows.extend([[id, '05:00:00', platform if origin else 'away', '10', '0'],
                              [id, at, 'away' if origin else platform, '20', drop],
                              [id, '27:00:00', 'away', '30', '0']])
        trip('forward')
        trip('reverse', platform='p2', direction='1', headsign='')  # Destination fallback.
        trip('removed', service='removed', at='13:00:00')
        trip('added', service='added', at='14:00:00')
        trip('night', service='sunday', at='24:05:00')
        trip('past-end', service='thursday', at='24:04:00')
        trip('origin', origin=True)
        trip('no-alighting', drop='1')
        trip('tram', route='tram')
        trip('intercity', route='ic')
        trip('bus-stop', platform='bus')
        trip('expired', service='expired')
        tables['trips.txt'] = (["route_id", "service_id", "trip_id", "trip_headsign", "direction_id"], trip_rows)
        # Reverse file order to verify origins/termini do not depend on row order.
        tables['stop_times.txt'] = (["trip_id", "arrival_time", "stop_id", "stop_sequence", "drop_off_type"], list(reversed(call_rows)))
        if not exceptions_only:
            tables['calendar.txt'] = (["service_id", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "start_date", "end_date"], [
                ['daily', 1, 1, 1, 1, 1, 1, 1, '20261129', '20261203'],
                ['removed', 1, 1, 1, 1, 1, 1, 1, '20261129', '20261203'],
                ['sunday', 0, 0, 0, 0, 0, 0, 1, '20261129', '20261203'],
                ['thursday', 0, 0, 0, 1, 0, 0, 0, '20261129', '20261203'],
                ['expired', 1, 1, 1, 1, 1, 1, 1, '20261101', '20261129']])
        exceptions = [['removed', '20261201', '2'], ['added', '20261202', '1']]
        if exceptions_only:
            exceptions += [['daily', day, '1'] for day in ('20261130', '20261201', '20261202', '20261203')]
        tables['calendar_dates.txt'] = (["service_id", "date", "exception_type"], exceptions)
        with zipfile.ZipFile(path, 'w') as archive:
            for name, (header, values) in tables.items():
                text = io.StringIO()
                writer = csv.writer(text)
                writer.writerow(header)
                writer.writerows(values)
                archive.writestr(name, text.getvalue())

    def test_calendars_exceptions_midnight_boundaries_modes_and_station_children(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.zip'
            self.fixture(path)
            data = extract(path, date(2026, 11, 30), date(2026, 12, 3))
            events = data['events']
            self.assertEqual(data['counts_by_date'], {'2026-11-30': 4, '2026-12-01': 2, '2026-12-02': 4, '2026-12-03': 3})
            self.assertEqual({e['trip_id'] for e in events}, {'forward', 'reverse', 'removed', 'added', 'night'})
            self.assertEqual(len({e['id'] for e in events}), len(events))
            night = next(e for e in events if e['trip_id'] == 'night')
            self.assertEqual(night['arrival'], '2026-11-30T00:05:00+01:00')
            self.assertEqual(night['service_date'], '2026-11-29')
            self.assertEqual(next(e for e in events if e['trip_id'] == 'reverse')['destination'], 'Elsewhere')
            for day in data['dates']:
                self.assertEqual({e['direction_id'] for e in events if e['date'] == day}, {'0', '1'})
            again = extract(path, date(2026, 11, 30), date(2026, 12, 3))
            self.assertEqual(events, again['events'])

    def test_calendar_dates_alone_can_define_service(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.zip'
            self.fixture(path, exceptions_only=True)
            data = extract(path, date(2026, 11, 30), date(2026, 12, 3))
            self.assertEqual(data['counts_by_date'], {'2026-11-30': 2, '2026-12-01': 2, '2026-12-02': 3, '2026-12-03': 2})

    def test_gtfs_noon_minus_twelve_hours_handles_dst_service_day(self):
        # Spring-forward service midnight is 23:00 on the preceding local date.
        self.assertEqual(arrival_datetime(date(2026, 3, 29), '03:00:00').isoformat(), '2026-03-29T03:00:00+02:00')
        self.assertEqual(arrival_datetime(date(2026, 11, 30), '25:05:00').isoformat(), '2026-12-01T01:05:00+01:00')


if __name__ == '__main__':
    unittest.main()
