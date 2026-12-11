"""Offline tests for fetch_day.py: complete departures from an airport.
Run from the project folder:  python3 -m unittest discover -s tests -v"""
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_day  # noqa: E402
import loaders  # noqa: E402
import synth  # noqa: E402
from sources import _haversine_nm  # noqa: E402

COS = {"icao": "KCOS", "name": "Colorado Springs", "lat": 38.8058, "lon": -104.7008, "elev_ft": 6187.0}


def departure(heading=90.0, minutes=30):
    """On the ground at the field, climbs out, then cruises straight away from it (~60 nm in 30 min)."""
    return synth.simulate([(300, 0, 600, 100), (minutes * 60, 0, 0, 120)], COS["lat"], COS["lon"], COS["elev_ft"],
                          0, heading, on_ground_first=6)


def arrival():
    """First heard 30 nm out at 5,000 ft above the field, descending toward it."""
    return synth.simulate([(900, 0, -500, 120)], COS["lat"] + 0.5, COS["lon"], COS["elev_ft"] + 5000, 120, 180)


def low_final():
    """First heard 2 nm from the field, 800 ft above it, still descending: near the field but never climbs."""
    return synth.simulate([(120, 0, -300, 80)], COS["lat"] + 0.03, COS["lon"], COS["elev_ft"] + 800, 80, 180)


def taxiing():
    return synth.simulate([], COS["lat"], COS["lon"], COS["elev_ft"], 0, 90, on_ground_first=30)


def overflight():
    return synth.simulate([(1200, 0, 0, 400)], COS["lat"], COS["lon"] - 0.5, 30000, 400, 90)


def chain(*legs, gap=3600, flag=True):
    """Join legs into one trace, shifting later legs in time (and optionally marking each start as a new leg)."""
    out, t = [], 0.0
    for k, leg in enumerate(legs):
        pts = [[p[0] + t, *p[1:]] for p in leg]
        if k and flag:
            pts[0][6] = (pts[0][6] or 0) | 2
        out += pts
        t = pts[-1][0] + gap
    return out


def split_at(pts, k, gap_s, dlat=0.0):
    """Cut a trace after k fixes, as a track dropout would: the rest resumes gap_s later as a new leg."""
    rest = [[p[0] + gap_s, p[1] + dlat, *p[2:]] for p in pts[k:]]
    rest[0][6] = (rest[0][6] or 0) | 2
    return pts[:k] + rest


def keep(pts, follow_gap_s=fetch_day.LEG_GAP_S):
    return fetch_day.departure_trace({"icao": "a1", "trace": pts}, COS, 3, 1000, 500, follow_gap_s)


class Detection(unittest.TestCase):
    def test_departure_is_kept_complete_not_trimmed(self):
        pts = departure()
        out = keep(pts)
        self.assertIsNotNone(out)
        self.assertEqual(len(out["trace"]), len(pts))                       # every fix, from takeoff to the end
        far = _haversine_nm(COS["lat"], COS["lon"], np.array([p[1] for p in out["trace"]]),
                            np.array([p[2] for p in out["trace"]])).max()
        self.assertGreater(far, 50)                                         # well outside the old 30 nm window
        trimmed = fetch_day.trim_trace({"trace": pts}, COS, 10, 30, 5000)   # what area mode would have kept
        self.assertLess(len(trimmed["trace"]), len(pts))

    def test_non_departures_are_rejected(self):
        for name, leg in (("arrival", arrival()), ("low final", low_final()), ("taxiing", taxiing()),
                          ("overflight", overflight())):
            self.assertIsNone(keep(leg), name)

    def test_only_the_departure_leg_of_a_mixed_trace_is_kept(self):
        a, d = arrival(), departure()
        out = keep(chain(a, d))                       # arrives, later departs again (e.g. a day of flying)
        self.assertEqual(len(out["trace"]), len(d))
        self.assertTrue(out["trace"][0][6] & 2)       # start flagged, so the loader makes it its own flight
        out = keep(chain(d, a))                       # departs, later arrives: only the departure is kept
        self.assertEqual(len(out["trace"]), len(d))

    def test_two_departures_stay_separate_flights(self):
        d = departure()
        out = keep(chain(d, d, gap=2400, flag=False))                       # 40-minute silence, no leg flag
        self.assertEqual(len(out["trace"]), 2 * len(d))
        self.assertEqual(sum(1 for p in out["trace"] if p[6] & 2), 2)

    def test_turnaround_heard_throughout_is_still_a_departure(self):
        """A big airport: heard landing, taxiing, parked and taking off again with no gap and no leg flag."""
        a, d = arrival(), departure()
        out = keep(chain(a, taxiing(), d, gap=5, flag=False))
        self.assertIsNotNone(out)
        self.assertEqual(sum(1 for p in out["trace"] if p[6] & 2), 1)       # one flight: the departure
        self.assertGreaterEqual(len(out["trace"]), len(d))                  # all of it (plus a little taxi)
        self.assertLessEqual(out["trace"][-1][0] - out["trace"][0][0],
                             d[-1][0] - d[0][0] + fetch_day.TAXI_LEAD_S + 10)

    def test_two_turnarounds_give_two_departures(self):
        d = departure()
        out = keep(chain(d, taxiing(), d, gap=5, flag=False))
        self.assertEqual(sum(1 for p in out["trace"] if p[6] & 2), 2)

    def test_thresholds(self):
        pts = departure()
        self.assertIsNone(fetch_day.departure_trace({"trace": pts}, COS, 3, 1000, 50000))          # climb too big
        elsewhere = dict(COS, lat=COS["lat"] + 1.0)
        self.assertIsNone(fetch_day.departure_trace({"trace": pts}, elsewhere, 3, 1000, 500))      # not at that field


class Following(unittest.TestCase):
    """The aircraft is followed by its ICAO address across track dropouts, so the flight stays complete."""

    def test_dropout_while_airborne_is_rejoined_into_one_flight(self):
        d = departure()
        out = keep(split_at(d, 150, 360))                                    # 6 minutes with no fixes
        self.assertEqual(len(out["trace"]), len(d))
        self.assertEqual(sum(1 for p in out["trace"] if p[6] & 2), 1)       # one flight, not two

    def test_without_following_the_flight_is_cut_at_the_dropout(self):
        out = keep(split_at(departure(), 150, 360), follow_gap_s=0)
        self.assertEqual(len(out["trace"]), 150)

    def test_several_dropouts_are_all_bridged(self):
        d = departure()
        out = keep(split_at(split_at(d, 100, 300), 250, 400))
        self.assertEqual(len(out["trace"]), len(d))
        self.assertEqual(sum(1 for p in out["trace"] if p[6] & 2), 1)

    def test_a_landing_ends_the_flight(self):
        d = departure()
        last = d[149]
        ground = [last[0] + 5, last[1], last[2], "ground", 0.0, last[5], 0, 0, None]
        out = keep(split_at(d[:150] + [ground] + d[150:], 151, 300))         # lands, later flies again
        self.assertEqual(len(out["trace"]), 151)

    def test_gap_longer_than_follow_gap_is_not_joined(self):
        d = departure()
        self.assertEqual(len(keep(split_at(d, 150, 45 * 60))["trace"]), 150)
        self.assertEqual(len(keep(split_at(d, 150, 45 * 60), follow_gap_s=3600)["trace"]), len(d))

    def test_a_jump_too_big_to_fly_is_not_joined(self):
        out = keep(split_at(departure(), 150, 360, dlat=5.0))                # 300 nm in 6 minutes
        self.assertEqual(len(out["trace"]), 150)


class EndToEnd(unittest.TestCase):
    def test_main_writes_only_complete_departures(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp = Path(tmp.name)
        traces = {"aaaaaa": departure(), "bbbbbb": arrival(), "cccccc": overflight(), "dddddd": low_final()}
        tar_path = tmp / "day.tar"
        with tarfile.open(tar_path, "w") as tar:
            for icao, pts in traces.items():
                raw = json.dumps(synth.trace(icao, pts, call=icao.upper())).encode()
                info = tarfile.TarInfo(f"traces/{icao[-2:]}/trace_full_{icao}.json")
                info.size = len(raw)
                tar.addfile(info, io.BytesIO(raw))
        orig = fetch_day.lookup_airport
        fetch_day.lookup_airport = lambda code: COS
        self.addCleanup(setattr, fetch_day, "lookup_airport", orig)
        out = tmp / "globe"
        fetch_day.main(["2025-06-01", "KCOS", "--local", str(tar_path), "--out", str(out)])
        folder = out / "2025-06-01" / "KCOS_departures"
        files = sorted(p.name for p in folder.glob("trace_*.json"))
        self.assertEqual(files, ["trace_full_aaaaaa.json"])
        df = loaders.load_path(folder, verbose=False)
        self.assertEqual(len(df), len(departure()))
        far = _haversine_nm(COS["lat"], COS["lon"], df["lat"].to_numpy(), df["lon"].to_numpy()).max()
        self.assertGreater(far, 50)

    def test_point_mode_follows_a_flight_across_a_dropout(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp = Path(tmp.name)
        full = departure()
        tar_path = tmp / "day.tar"
        with tarfile.open(tar_path, "w") as tar:
            raw = json.dumps(synth.trace("ffffff", split_at(full, 150, 360), call="DROP1")).encode()
            info = tarfile.TarInfo("traces/ff/trace_full_ffffff.json")
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
        out = tmp / "globe"
        fetch_day.main(["2025-06-01", "--point", "38.8058,-104.7008", "--elev", "6187", "--local", str(tar_path),
                        "--out", str(out)])
        folder = out / "2025-06-01" / "PT_38.8058_-104.7008_departures"
        df = loaders.load_path(folder, verbose=False)
        self.assertEqual(df["flight_id"].nunique(), 1)
        self.assertEqual(len(df), len(full))


if __name__ == "__main__":
    unittest.main()
