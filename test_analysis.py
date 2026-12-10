"""Offline tests for features.py, dashboard.py and the analyze/plot commands.
Run from the project folder:  python3 -m unittest discover -s tests -v"""
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dashboard  # noqa: E402
import features  # noqa: E402
import loaders  # noqa: E402
import my_features  # noqa: E402
import sources  # noqa: E402
import synth  # noqa: E402

features.load_custom()
_SELECTED = features.FEATURE_ALLOWLIST        # my_features.py's feature list; the tests below use every built-in
features.FEATURE_ALLOWLIST = None             # feature, so it is switched off here and tested in FeatureList


def known_flight(fid="x-0", turn=3.0, climb_fpm=600.0, speed=100.0, n=240, dt=1.0, t0=1.79e9):
    """Constant turn rate, constant climb, constant speed: every derived number has a known answer."""
    rows, lat, lon, hdg, alt = [], 39.0, -105.0, 0.0, 7000.0
    for i in range(n):
        rows.append({"time": t0 + i * dt, "icao24": "abc123", "callsign": "TEST1", "lat": lat, "lon": lon,
                     "alt_ft": alt, "speed_kt": speed, "track_deg": hdg % 360, "flight_id": fid,
                     "origin": "", "dest": "", "type": "C172", "reg": "N1", "desc": "", "category": ""})
        hdg += turn * dt
        alt += climb_fpm * dt / 60
        d = speed * dt / 3600
        lat += d * math.cos(math.radians(hdg)) / 60
        lon += d * math.sin(math.radians(hdg)) / (60 * math.cos(math.radians(lat)))
    return pd.DataFrame(rows)


class Metrics(unittest.TestCase):
    def test_turn_climb_and_accel_known_values(self):
        fixes, table = features.compute(known_flight(), min_fixes=2)
        r = table.iloc[0]
        self.assertAlmostEqual(r["mean_abs_turn_rate_deg_s"], 3.0, places=3)
        self.assertAlmostEqual(r["mean_abs_vertical_rate_fpm"], 600.0, places=1)
        self.assertAlmostEqual(r["mean_abs_acceleration_kt_s"], 0.0, places=6)
        self.assertAlmostEqual(r["duration_min"], 239 / 60, places=3)
        self.assertEqual(r["observations"], 240)

    def test_turn_rate_handles_359_to_1_wraparound(self):
        df = known_flight(turn=3.0, n=400)          # heading passes through 360 several times
        fixes, _ = features.compute(df, min_fixes=2)
        self.assertLess(fixes["turn_rate_deg_s"].abs().max(), 3.01)
        self.assertGreater(fixes["turn_rate_deg_s"].abs().min(), 2.99)

    def test_ground_fixes_do_not_create_a_fake_climb(self):
        df = known_flight(climb_fpm=0.0, n=60)
        df.loc[:9, "alt_ft"] = 0.0                    # first ten fixes "on the ground" (stored as 0 ft)
        fixes, table = features.compute(df, min_fixes=2)
        self.assertEqual(int(fixes["on_ground"].sum()), 10)
        self.assertLess(table.iloc[0]["max_abs_vertical_rate_fpm"], 1.0)   # would be ~7000 ft in one step otherwise
        self.assertAlmostEqual(table.iloc[0]["airborne_fraction"], 50 / 60, places=3)

    def test_rates_blank_across_big_gaps(self):
        df = known_flight(n=10)
        df.loc[5:, "time"] += 600                      # 10-minute hole: no rate should span it
        fixes, _ = features.compute(df, split_gap_s=0, min_fixes=2)
        self.assertTrue(np.isnan(fixes["turn_rate_deg_s"].iloc[5]))

    def test_distance_flown_roughly_speed_times_time(self):
        _, table = features.compute(known_flight(turn=0.0, speed=120.0, n=361), min_fixes=2)
        self.assertAlmostEqual(table.iloc[0]["distance_nm"], 120.0 * 360 / 3600, delta=0.1)

    def test_airport_features(self):
        ap = {"icao": "KXXX", "name": "x", "lat": 39.0, "lon": -105.0, "elev_ft": 6500.0}
        fixes, table = features.compute(known_flight(turn=0.0, n=100), airport=ap, min_fixes=2)
        self.assertAlmostEqual(table.iloc[0]["max_agl_ft"], 7000 + 600 * 99 / 60 - 6500, places=1)
        self.assertLess(table.iloc[0]["min_dist_airport_nm"], 0.01)
        _, t2 = features.compute(known_flight(), min_fixes=2)
        self.assertNotIn("max_agl_ft", t2.columns)     # airport features only exist when an airport is given


class Splitting(unittest.TestCase):
    def test_gap_splits_one_aircraft_into_two_flights(self):
        a, b = known_flight(n=50), known_flight(n=50, t0=1.79e9 + 7200)
        _, table = features.compute(pd.concat([a, b], ignore_index=True), min_fixes=2)
        self.assertEqual(list(table.index), ["x-0", "x-0#1"])
        _, whole = features.compute(pd.concat([a, b], ignore_index=True), split_gap_s=0, min_fixes=2)
        self.assertEqual(len(whole), 1)

    def test_min_fixes_drops_tiny_flights(self):
        df = pd.concat([known_flight("a", n=3), known_flight("b", n=30)], ignore_index=True)
        _, table = features.compute(df, min_fixes=5)
        self.assertEqual(list(table.index), ["b"])


class Quality(unittest.TestCase):
    def test_quality_flag_and_thresholds_are_adjustable(self):
        df = known_flight(n=150, dt=1.0)               # 2.5 minutes: below the 10-minute default
        _, table = features.compute(df, min_fixes=2)
        self.assertFalse(table.iloc[0]["quality_pass"])
        old = dict(features.QUALITY)
        try:
            features.QUALITY.update(min_duration_min=2, min_observations=100)
            _, table = features.compute(df, min_fixes=2)
            self.assertTrue(table.iloc[0]["quality_pass"])
        finally:
            features.QUALITY.clear()
            features.QUALITY.update(old)


class Registry(unittest.TestCase):
    def test_user_metric_and_feature_are_computed(self):
        @features.fix_metric("t_test_double_speed", "x2", "kt")
        def m(df, ctx):
            return df["speed_kt"] * 2

        @features.flight_feature("t_test_max2", "max x2", "kt", 0)
        def f(g, ctx):
            return g["t_test_double_speed"].max()
        try:
            fixes, table = features.compute(known_flight(speed=100.0), min_fixes=2)
            self.assertEqual(table.iloc[0]["t_test_max2"], 200.0)
            self.assertIn("t_test_double_speed", fixes.columns)
        finally:
            features.FIX_METRICS.pop("t_test_double_speed")
            features.FLIGHT_FEATURES.pop("t_test_max2")

    def test_a_buggy_feature_warns_instead_of_crashing(self):
        @features.flight_feature("t_test_bug", "bug")
        def bad(g, ctx):
            return g["no_such_column"].max()
        try:
            _, table = features.compute(known_flight(), min_fixes=2)
            self.assertTrue(np.isnan(table.iloc[0]["t_test_bug"]))
            self.assertIn("observations", table.columns)
        finally:
            features.FLIGHT_FEATURES.pop("t_test_bug")

    def test_bundled_my_features_example_loaded(self):
        features.load_custom()
        self.assertIn("max_speed_mph", features.FLIGHT_FEATURES)
        self.assertIn("speed_vs_altitude", features.CUSTOM_PLOTS)

    def test_find_flight(self):
        _, table = features.compute(pd.concat([known_flight("a-0"), known_flight("b-0")], ignore_index=True), min_fixes=2)
        self.assertEqual(features.find_flight(table, "a-0"), ["a-0"])
        self.assertEqual(len(features.find_flight(table, "test")), 2)       # callsign prefix matches both
        self.assertEqual(features.find_flight(table, "zzz"), [])


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name) / "traces"
        synth.make_traces(cls.dir, n_patterns=4, n_cruise=3, n_orbit=3, seed=7)
        cls.df = loaders.load_path(cls.dir, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_dashboard_builds_and_is_valid_json(self):
        fixes, table = features.compute(self.df)
        out = dashboard.build_dashboard(fixes, table, Path(self.tmp.name) / "d.html", "T <test>")
        html = out.read_text(encoding="utf-8")
        self.assertIn("&lt;test&gt;", html)                                  # title is escaped
        self.assertNotIn("NaN", html.split("const D = ")[1].split(";\nconst $")[0])
        payload = json.loads(re.search(r"const D = (.*?);\nconst \$", html, re.S).group(1).replace("<\\/", "</"))
        self.assertEqual(len(payload["flights"]), len(table))
        f0 = payload["flights"][0]
        self.assertEqual(len(f0["t"]), len(f0["m"]["altitude_ft"]))
        self.assertTrue(all(m["name"] in f0["m"] for m in payload["metrics"]))

    def test_downsampling_keeps_last_point(self):
        fixes, table = features.compute(self.df)
        p = dashboard.build_payload(fixes, table, None, max_points=20)
        for f in p["flights"]:
            self.assertLessEqual(len(f["t"]), 21)
        last = fixes[fixes["flight_id"] == p["flights"][0]["id"]]["time"]
        self.assertAlmostEqual(p["flights"][0]["t"][-1], (last.iloc[-1] - last.iloc[0]) / 60, places=2)

    def test_cluster_labels(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed")
        _, table = features.compute(self.df)
        lab = features.cluster_flights(table, eps=0.5, min_samples=2)
        self.assertEqual(len(lab), len(table))
        self.assertTrue((lab.dropna() >= -1).all())

    def test_cli_analyze_writes_dashboard_and_csv(self):
        import adsb_playback
        out, csv = Path(self.tmp.name) / "a.html", Path(self.tmp.name) / "a.csv"
        adsb_playback.main(["analyze", str(self.dir), "-o", str(out), "--csv", str(csv)])
        self.assertGreater(out.stat().st_size, 10_000)
        t = pd.read_csv(csv, index_col=0)
        self.assertIn("mean_abs_turn_rate_deg_s", t.columns)

    def test_cli_render_still_works(self):
        import adsb_playback
        out = Path(self.tmp.name) / "r.html"
        adsb_playback.main(["render", str(self.dir), "-o", str(out), "--no-enrich", "--no-overlays"])
        self.assertTrue(out.exists())


class HeadingTargets(unittest.TestCase):
    """Dynamic / static heading, absolute-maximum differences, deviations and 180_turns."""

    @staticmethod
    def out_and_back():
        # north for 60 fixes, then south for 120: it ends 0.06 deg south of where it started
        df = known_flight(turn=0.0, n=180, climb_fpm=0.0)
        df["lat"] = np.r_[39.0 + 0.001 * np.arange(60), 39.06 - 0.001 * np.arange(120)]
        df["lon"] = -105.0
        df["track_deg"] = np.r_[np.zeros(60), np.full(120, 180.0)]
        return df

    def test_straight_flight_has_no_deviation(self):
        fixes, table = features.compute(known_flight(turn=0.0, n=200), min_fixes=2)
        r = table.iloc[0]
        for c in ("deviation_1_max_deg", "deviation_1_mean_deg", "deviation_2_max_deg", "deviation_2_mean_deg"):
            self.assertAlmostEqual(r[c], 0.0, places=2)
        self.assertEqual(r["180_turns"], 0)

    def test_out_and_back_is_one_180_turn(self):
        fixes, table = features.compute(self.out_and_back(), min_fixes=2)
        r = table.iloc[0]
        self.assertEqual(r["180_turns"], 1)
        for n in (1, 2):                                   # weighted: positive, but below the unweighted 180
            self.assertGreater(r[f"deviation_{n}_max_deg"], 50)
            self.assertLess(r[f"deviation_{n}_max_deg"], 180)
            self.assertLess(r[f"deviation_{n}_mean_deg"], r[f"deviation_{n}_max_deg"])

    def test_sigmoid_weight_is_near_zero_at_launch_and_rises(self):
        w = my_features.deviation_weight_at([0, 1, 3, 6, 20])
        self.assertLess(w[0], 0.1)
        self.assertAlmostEqual(w[2], 0.5, places=6)        # 0.5 at WEIGHT_MIDPOINT_NM
        self.assertTrue(np.all(np.diff(w) > 0))
        self.assertGreater(w[-1], 0.99)
        fixes, _ = features.compute(self.out_and_back(), min_fixes=2)
        self.assertAlmostEqual(fixes["launch_distance_nm"].iloc[0], 0.0, places=6)
        self.assertAlmostEqual(fixes["deviation_weight"].iloc[0], float(w[0]), places=6)
        # weighted deviation = weight x |difference|
        r = fixes.iloc[30]
        self.assertAlmostEqual(r["deviation_1_deg"], r["deviation_weight"] * abs(r["dynamic_diff_deg"]), places=6)

    def test_every_point_carries_the_flights_maximum(self):
        fixes, _ = features.compute(self.out_and_back(), min_fixes=2)
        self.assertAlmostEqual(fixes["dynamic_max_abs_diff_deg"].min(), 180.0, places=1)
        self.assertAlmostEqual(fixes["dynamic_max_abs_diff_deg"].max(), 180.0, places=1)
        self.assertAlmostEqual(fixes["static_max_abs_diff_deg"].iloc[0], 180.0, places=1)
        self.assertAlmostEqual(fixes["static_heading_deg"].iloc[0], 180.0, places=1)    # first fix -> last fix is due south
        self.assertAlmostEqual(fixes["dynamic_heading_deg"].iloc[10], 180.0, places=1)
        self.assertTrue(np.isnan(fixes["dynamic_heading_deg"].iloc[-1]))                # on top of the final point

    def test_heading_wraparound(self):
        self.assertAlmostEqual(float(my_features._wrap180(np.array(359.0) - np.array(1.0))), -2.0)
        self.assertAlmostEqual(float(my_features._wrap180(np.array(1.0) - np.array(359.0))), 2.0)


class ClusterPage(unittest.TestCase):
    FEW = ["max_turn_rate_speed_deg_s", "deviation_1_max_deg", "mean_speed_kt", "max_altitude_ft"]

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name) / "traces"
        synth.make_traces(d, n_patterns=8, n_cruise=6, n_orbit=6, seed=5)
        cls.fixes, cls.table = features.compute(loaders.load_path(d, verbose=False))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_page_builds_and_models_match_sklearn(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed")
        import clusters
        out = clusters.build_page(self.table, Path(self.tmp.name) / "c.html", "T <x>", "map.html", verbose=False,
                                  only=self.FEW)
        html = out.read_text(encoding="utf-8")
        self.assertIn("&lt;x&gt;", html)
        payload = json.loads(re.search(r"const D = (.*?);\nconst \$", html, re.S).group(1).replace("<\\/", "</"))
        self.assertEqual(len(payload["flights"]), len(self.table))
        self.assertTrue(payload["models"])
        i = [f["name"] for f in payload["features"]].index("deviation_1_max_deg")
        j = [f["name"] for f in payload["features"]].index("max_turn_rate_speed_deg_s")
        m = payload["models"][f"{min(i, j)},{max(i, j)}"]
        self.assertAlmostEqual(sum(c[0] for c in m["g"]), 1.0, places=5)       # GMM weights sum to 1
        self.assertAlmostEqual(sum(c[1] for c in m["q"]), 1.0, places=5)       # QDA priors sum to 1
        self.assertTrue(all(c[3] > 0 and c[5] > 0 for c in m["g"]))             # variances are positive

    def test_all_seven_models_are_fitted_and_stored(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed")
        import clusters
        p = clusters.build_payload(self.table, only=self.FEW, verbose=False)
        self.assertEqual(p["shown"], list(clusters.ALL_MODELS))
        m = p["models"]["0,1"]
        gx, gy = m["gs"]
        n_ok = sum(1 for r in p["x"] if r[0] is not None and r[1] is not None)
        self.assertEqual(m["n"], n_ok)
        self.assertEqual(len(m["km"]["c"]), 3)                                  # K-Means centres
        self.assertEqual(len(m["db"]["l"]), n_ok)                               # one DBSCAN label per flight
        self.assertEqual(len(m["if"]["f"]), n_ok)                               # one outlier flag per flight
        for key in ("if", "sv", "gb"):                                          # decision grids, one char per cell
            self.assertEqual(len(m[key]["g"]), gx * gy)
        self.assertTrue(all(48 <= ord(c) < 92 for c in m["sv"]["g"] + m["gb"]["g"] + m["if"]["g"]))
        for key in ("sv", "gb"):
            self.assertGreaterEqual(m[key]["acc"], 0.5)
        self.assertIn(m["if"]["n"], range(0, n_ok + 1))

    def test_models_can_be_limited(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed")
        import clusters
        p = clusters.build_payload(self.table, only=self.FEW, models=("gmm", "svm"), verbose=False)
        self.assertEqual(p["shown"], ["gmm", "svm"])
        m = p["models"]["0,1"]
        self.assertIn("g", m)
        self.assertIn("sv", m)
        self.assertNotIn("km", m)
        self.assertNotIn("gb", m)

    def test_cli_explore_writes_both_pages_and_the_fixes_csv(self):
        import adsb_playback
        out = Path(self.tmp.name) / "ex"
        fx = Path(self.tmp.name) / "fixes.csv"
        adsb_playback.main(["explore", str(Path(self.tmp.name) / "traces"), "-o", str(out), "--no-enrich",
                            "--fixes-csv", str(fx), "--models", "gmm,qda,kmeans,dbscan"])
        self.assertIn("clusters.html", (out / "map.html").read_text(encoding="utf-8"))
        self.assertTrue((out / "clusters.html").exists())
        cols = pd.read_csv(fx, nrows=2).columns
        for c in ("dynamic_heading_deg", "dynamic_max_abs_diff_deg", "deviation_weight", "deviation_1_deg",
                  "deviation_1_max_deg", "deviation_1_mean_deg", "static_heading_deg",
                  "static_max_abs_diff_deg", "deviation_2_deg", "deviation_2_max_deg", "deviation_2_mean_deg"):
            self.assertIn(c, cols)


class Efficiency(unittest.TestCase):
    def test_straight_flight_is_1(self):
        _, table = features.compute(known_flight(turn=0.0, n=200), min_fixes=2)
        self.assertAlmostEqual(table.iloc[0]["efficiency"], 1.0, places=3)
        self.assertAlmostEqual(table.iloc[0]["straight_line_distance_nm"], 100 * 199 / 3600, delta=0.05)

    def test_out_and_back_is_about_3(self):
        # north 0.059 deg, then south 0.119 deg: flew 0.178 deg to end 0.059 deg from the start
        _, table = features.compute(HeadingTargets.out_and_back(), min_fixes=2)
        self.assertAlmostEqual(table.iloc[0]["efficiency"], 3.0, delta=0.05)

    def test_half_circle_is_pi_over_2(self):
        _, table = features.compute(known_flight(turn=3.0, n=61, climb_fpm=0.0), min_fixes=2)
        self.assertAlmostEqual(table.iloc[0]["efficiency"], math.pi / 2, delta=0.1)

    def test_flight_ending_where_it_began_is_blank(self):
        _, table = features.compute(known_flight(turn=3.0, n=121, climb_fpm=0.0), min_fixes=2)   # full circle
        self.assertTrue(np.isnan(table.iloc[0]["efficiency"]))


class FeatureList(unittest.TestCase):
    def test_table_keeps_only_the_selected_features(self):
        self.assertIsNotNone(_SELECTED)
        features.FEATURE_ALLOWLIST = list(_SELECTED)
        try:
            _, table = features.compute(known_flight(turn=3.0, climb_fpm=600, n=240), min_fixes=2)
        finally:
            features.FEATURE_ALLOWLIST = None
        info = {"callsign", "icao24", "type", "reg", "desc", "origin", "dest", "start_time", "quality_pass"}
        self.assertEqual(set(table.columns), set(_SELECTED) | info)
        self.assertNotIn("duration_min", table.columns)

    def test_quality_flag_still_uses_the_hidden_features(self):
        features.FEATURE_ALLOWLIST = list(_SELECTED)
        try:
            _, table = features.compute(known_flight(n=150, dt=1.0), min_fixes=2)   # 2.5 min: fails the 10-min rule
        finally:
            features.FEATURE_ALLOWLIST = None
        self.assertNotIn("duration_min", table.columns)
        self.assertFalse(table.iloc[0]["quality_pass"])

    def test_the_selected_features_all_compute(self):
        self.assertEqual([n for n in _SELECTED if n not in features.FLIGHT_FEATURES], [])


class CombinedCsv(unittest.TestCase):
    def test_cli_writes_one_csv_with_adsb_data_and_flight_features(self):
        import adsb_playback
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name) / "traces"
        synth.make_traces(d, n_patterns=3, n_cruise=2, n_orbit=2, seed=2)
        out, out2 = Path(tmp.name) / "c.csv", Path(tmp.name) / "c2.csv"
        adsb_playback.main(["analyze", str(d), "-o", str(Path(tmp.name) / "a.html"), "--combined-csv", str(out)])
        adsb_playback.main(["analyze", str(d), "-o", str(Path(tmp.name) / "a.html"), "--combined-csv", str(out2),
                            "--point-metrics"])
        c, c2 = pd.read_csv(out), pd.read_csv(out2)
        for col in ("flight_id", "time_utc", "lat", "lon", "alt_ft", "speed_kt", "track_deg",
                    "max_turn_rate_speed_deg_s", "deviation_1_max_deg", "180_turns"):
            self.assertIn(col, c.columns)
        for col in ("dynamic_heading_deg", "dynamic_diff_deg", "deviation_1_deg", "deviation_2_deg"):
            self.assertIn(col, c.columns)                               # heading and deviation are always included
        self.assertNotIn("vertical_rate_fpm", c.columns)                # other per-fix metrics only on request
        self.assertIn("vertical_rate_fpm", c2.columns)
        self.assertEqual(len(c), len(c2))
        first = c.groupby("flight_id")["max_turn_rate_speed_deg_s"].nunique(dropna=False)
        self.assertTrue((first == 1).all())                             # same feature value on every row of a flight


if __name__ == "__main__":
    unittest.main()
