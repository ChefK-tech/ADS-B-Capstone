"""Format auto-detection tests for loaders.py. Run with:  python3 -m unittest discover -s tests -v"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import loaders  # noqa: E402

T0 = 1791391500  # 2026-10-07 16:45:00 UTC


class LoaderFormatTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.dir))

    def file(self, name, content):
        p = self.dir / name
        p.write_bytes(content if isinstance(content, bytes) else content.encode())
        return p

    def check(self, df, n, icao=None, alt=None):
        self.assertEqual(len(df), n, df)
        if icao:
            self.assertEqual(df["icao24"].iloc[0], icao)
        if alt is not None:
            self.assertAlmostEqual(df["alt_ft"].iloc[0], alt, delta=2)
        self.assertTrue(df["time"].is_monotonic_increasing)

    # ---- tables ----
    def test_flightradar24_csv_with_combined_position(self):
        p = self.file("fr24.csv", 'Timestamp,UTC,Callsign,Position,Altitude,Speed,Direction\n'
                                  f'{T0},2026-10-07T16:45:00Z,SWA123,"38.9,-104.8",12000,250,90\n'
                                  f'{T0 + 10},2026-10-07T16:45:10Z,SWA123,"38.9,-104.79",12100,251,90\n')
        df = loaders.load_file(p)
        self.check(df, 2, icao="swa123", alt=12000)
        self.assertAlmostEqual(df["lon"].iloc[1], -104.79)

    def test_opensky_trino_state_vectors_metric(self):
        p = self.file("sv.tsv", "time\ticao24\tlat\tlon\tvelocity\theading\tcallsign\tbaroaltitude\n"
                                f"{T0}\ta339a5\t38.99\t-104.88\t50\t240\tTHNDR06\t2743\n"
                                f"{T0 + 5}\ta339a5\t38.99\t-104.89\t50\t240\tTHNDR06\t2750\n")
        df = loaders.load_file(p)
        self.check(df, 2, icao="a339a5", alt=2743 * 3.28084)
        self.assertAlmostEqual(df["speed_kt"].iloc[0], 97.2, places=1)

    def test_separate_date_and_time_columns_semicolon(self):
        p = self.file("log.csv", "date;time;hex;lat;lon;alt\n2026-10-07;16:45:00;abc123;39;-105;9000\n"
                                 "2026-10-07;16:45:10;abc123;39.01;-105;9100\n")
        df = loaders.load_file(p)
        self.check(df, 2, icao="abc123")
        self.assertEqual(df["time"].iloc[0], T0)

    def test_parquet_and_excel(self):
        frame = pd.DataFrame({"time": [T0, T0 + 10], "icao24": ["abc123"] * 2, "lat": [39, 39.01],
                              "lon": [-105, -105], "altitude": [5000, 5100]})
        pq, xl = self.dir / "d.parquet", self.dir / "d.xlsx"
        frame.to_parquet(pq)
        frame.to_excel(xl, index=False)
        self.check(loaders.load_file(pq), 2, icao="abc123", alt=5000)
        self.check(loaders.load_file(xl), 2, icao="abc123", alt=5000)

    # ---- JSON ----
    def test_readsb_aircraft_json_folder(self):
        for k in range(3):
            self.file(f"history_{k}.json", json.dumps({"now": T0 + 5 * k, "aircraft": [
                {"hex": "a5d000", "flight": "N474AK ", "lat": 38.97 + k * 0.001, "lon": -104.82,
                 "alt_baro": 7000 + k * 50, "gs": 70, "track": 10, "seen_pos": 0.5, "t": "PA18"},
                {"hex": "a0a530", "lat": 38.5, "lon": -104.5, "alt_baro": "ground"}]}))
        df = loaders.load_path(self.dir, verbose=False)
        self.assertEqual(df["icao24"].nunique(), 2)
        tow = df[df.icao24 == "a5d000"]
        self.check(tow, 3, alt=7000)
        self.assertEqual(tow["type"].iloc[0], "PA18")
        self.assertEqual(df[df.icao24 == "a0a530"]["alt_ft"].iloc[0], 0)

    def test_tar1090_trace_gzipped_with_new_leg(self):
        trace = {"icao": "a339a5", "r": "N307DG", "t": "GLIM", "timestamp": T0, "trace": [
            [0, 38.97, -104.82, "ground", 0, 0, 0, None, {"flight": "THNDR06 "}],
            [30, 38.98, -104.82, 7500, 60, 0, 0, 500, None],
            [4000, 38.97, -104.82, 6600, 50, 180, 2, None, None],   # flag 2: new leg
            [4030, 38.98, -104.82, 7600, 60, 0, 0, None, None]]}
        p = self.file("trace_full_a339a5.json", gzip.compress(json.dumps(trace).encode()))
        df = loaders.load_file(p)
        self.check(df, 4, icao="a339a5", alt=0)
        self.assertEqual(df["flight_id"].nunique(), 2)
        self.assertEqual(set(df["callsign"]), {"THNDR06"})
        self.assertEqual(df["reg"].iloc[0], "N307DG")

    def test_opensky_states_and_track_responses(self):
        states = {"time": T0, "states": [["a7130c", "SWA3763 ", "United States", T0, T0, -118.0, 33.75, 8724.9,
                                          False, 228.36, 151.47, -10.73, None, 9250.68, "6643", False, 0]]}
        track = {"icao24": "a39ab4", "callsign": "DAL2028 ", "startTime": T0, "endTime": T0 + 20,
                 "path": [[T0, 33.94, -118.43, 0, 262, False], [T0 + 20, 33.94, -118.45, 304, 262, False]]}
        s = loaders.load_file(self.file("states.json", json.dumps(states)))
        self.check(s, 1, icao="a7130c", alt=8724.9 * 3.28084)
        tr = loaders.load_file(self.file("track.json", json.dumps(track)))
        self.check(tr, 2, icao="a39ab4")
        self.assertAlmostEqual(tr["alt_ft"].iloc[1], 304 * 3.28084, delta=1)

    def test_json_lines_records(self):
        lines = "\n".join(json.dumps({"ts": (T0 + k) * 1000, "icao": "ABC123", "latitude": 39 + k * 0.001,
                                      "longitude": -105, "altitude": 3000}) for k in range(3))
        self.check(loaders.load_file(self.file("rec.jsonl", lines)), 3, icao="abc123", alt=3000)

    def test_geojson_linestring_with_coord_times(self):
        gj = {"type": "FeatureCollection", "features": [{"type": "Feature",
              "properties": {"name": "THNDR06", "icao24": "a339a5", "callsign": "THNDR06",
                             "coordTimes": ["2026-10-07T16:45:00Z", "2026-10-07T16:45:10Z"]},
              "geometry": {"type": "LineString", "coordinates": [[-104.88, 38.99, 2743], [-104.89, 38.99, 2750]]}}]}
        self.check(loaders.load_file(self.file("t.geojson", json.dumps(gj))), 2, icao="a339a5", alt=2743 * 3.28084)

    # ---- XML ----
    def test_kml_gx_track(self):
        kml = f"""<?xml version="1.0"?><kml xmlns="http://www.opengis.net/kml/2.2" xmlns:gx="http://www.google.com/kml/ext/2.2">
          <Document><Placemark><name>THNDR06</name><description>a339a5 · N307DG</description><gx:Track>
          <when>2026-10-07T16:45:00Z</when><when>2026-10-07T16:45:10Z</when>
          <gx:coord>-104.88 38.99 2743</gx:coord><gx:coord>-104.89 38.99 2750</gx:coord>
          </gx:Track></Placemark></Document></kml>"""
        df = loaders.load_file(self.file("t.kml", kml))
        self.check(df, 2, icao="a339a5", alt=2743 * 3.28084)
        self.assertEqual(df["time"].iloc[0], T0)

    def test_gpx_track(self):
        gpx = """<?xml version="1.0"?><gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"><trk><name>N474AK</name>
          <trkseg><trkpt lat="38.97" lon="-104.82"><ele>2000</ele><time>2026-10-07T16:45:00Z</time></trkpt>
          <trkpt lat="38.98" lon="-104.82"><ele>2100</ele><time>2026-10-07T16:45:30Z</time></trkpt></trkseg></trk></gpx>"""
        self.check(loaders.load_file(self.file("t.gpx", gpx)), 2, icao="n474ak", alt=2000 * 3.28084)

    # ---- wrappers / errors ----
    def test_zip_archive_of_mixed_files(self):
        z = self.dir / "bundle.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("a.csv", f"time,hex,lat,lon\n{T0},aaa111,39,-105\n{T0 + 10},aaa111,39.01,-105\n")
            zf.writestr("b.json", json.dumps({"now": T0, "aircraft": [{"hex": "bbb222", "lat": 38, "lon": -104}]}))
            zf.writestr("notes.md", "ignored")
        df = loaders.load_path(z, verbose=False)
        self.assertEqual(sorted(df["icao24"].unique()), ["aaa111", "bbb222"])

    def test_unrecognised_file_gives_clear_error(self):
        with self.assertRaisesRegex(ValueError, "could not find column"):
            loaders.load_file(self.file("x.csv", "foo,bar\n1,2\n"))


if __name__ == "__main__":
    unittest.main()
