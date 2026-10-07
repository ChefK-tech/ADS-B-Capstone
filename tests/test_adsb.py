"""Offline tests for the data pipeline. Run with:  python3 -m unittest discover -s tests -v"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis  # noqa: E402
import reference  # noqa: E402
import sources  # noqa: E402
from render import build_payload, render_html  # noqa: E402

KAFF = {"icao": "KAFF", "name": "USAF Academy Airfield", "lat": 38.9725, "lon": -104.8211, "elev_ft": 6572.0}
NM_LAT = 1 / 60  # degrees of latitude per nautical mile


def path(icao, t0, n, lat0, lon0, dlat=0.0, dlon=0.0, alt0=7000, dalt=0, dt=10, **cols):
    """A straight synthetic track: n fixes every dt seconds, moving dlat/dlon degrees per fix."""
    rows = [{"time": t0 + k * dt, "icao24": icao, "callsign": cols.get("callsign", icao.upper()),
             "lat": lat0 + k * dlat, "lon": lon0 + k * dlon, "alt_ft": alt0 + k * dalt,
             "speed_kt": None, "track_deg": None, **{c: v for c, v in cols.items() if c != "callsign"}}
            for k in range(n)]
    return pd.DataFrame(rows)


class NormalizeTests(unittest.TestCase):
    def test_drops_impossible_jump_and_fills_speed(self):
        df = path("abc123", 1000, 6, 39.0, -105.0, dlat=0.5 * NM_LAT)  # 0.5 nm / 10 s = 180 kt
        df.loc[3, "lat"] = 45.0                                         # teleport: thousands of knots
        out = sources.normalize(df)
        self.assertEqual(len(out), 5)
        self.assertNotIn(45.0, out["lat"].tolist())
        self.assertAlmostEqual(out["speed_kt"].iloc[1], 180, delta=2)

    def test_flight_id_defaults_to_icao_and_text_cols_are_filled(self):
        df = path("ABC123", 0, 3, 39, -105, dlat=0.001)
        df["callsign"] = ["", "TEST1", ""]
        out = sources.normalize(df)
        self.assertEqual(set(out["flight_id"]), {"abc123"})
        self.assertEqual(set(out["callsign"]), {"TEST1"})
        for col in sources.FLIGHT_COLUMNS:
            self.assertIn(col, out.columns)

    def test_drops_rows_without_position_and_duplicates(self):
        df = path("a", 0, 4, 39, -105, dlat=0.001)
        df.loc[1, "lat"] = None
        df = pd.concat([df, df.iloc[[0]]])
        self.assertEqual(len(sources.normalize(df)), 3)


class LoaderTests(unittest.TestCase):
    def write(self, text, suffix=".csv"):
        f = tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False)
        f.write(text)
        f.close()
        self.addCleanup(Path(f.name).unlink)
        return f.name

    def test_csv_aliases_and_millisecond_times(self):
        name = self.write("Timestamp,hex,flight,latitude,lng,altitude\n"
                          "1700000000000,A1B2C3,UAL1,39.0,-105.0,30000\n"
                          "1700000010000,A1B2C3,UAL1,39.01,-105.0,30100\n")
        df = sources.load_file(name)
        self.assertEqual(df["time"].tolist(), [1700000000, 1700000010])
        self.assertEqual(df["icao24"].iloc[0], "a1b2c3")
        self.assertEqual(df["alt_ft"].iloc[1], 30100)

    def test_csv_iso_times_and_opensky_metric_units(self):
        name = self.write("time,icao24,callsign,lat,lon,baro_altitude,velocity\n"
                          "2026-10-07T12:00:00Z,abc,X,39,-105,1000,100\n"
                          "2026-10-07T12:00:10Z,abc,X,39.003,-105,1000,100\n")
        df = sources.load_file(name)
        self.assertEqual(df["time"].iloc[0], pd.Timestamp("2026-10-07T12:00:00Z").timestamp())
        self.assertAlmostEqual(df["alt_ft"].iloc[0], 3280.84, places=1)
        self.assertAlmostEqual(df["speed_kt"].iloc[0], 194.4, places=1)

    def test_csv_missing_position_columns_is_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "could not find"):
            sources.load_file(self.write("time,icao24\n1,abc\n"))

    def test_csv_round_trips_flight_columns(self):
        df = path("abc", 0, 3, 39, -105, dlat=0.001, flight_id="abc-0", origin="KAFF", type="PA25", reg="N1")
        name = self.write("")
        sources.normalize(df).to_csv(name, index=False)
        back = sources.load_file(name)
        self.assertEqual(back[["flight_id", "origin", "type", "reg"]].iloc[0].tolist(), ["abc-0", "KAFF", "PA25", "N1"])

    def test_sbs_carries_callsign_and_velocity_forward(self):
        name = self.write(
            "MSG,1,1,1,A1B2C3,1,2026/10/07,12:00:00.000,2026/10/07,12:00:00.000,TEST123,,,,,,,,,,,\n"
            "MSG,3,1,1,A1B2C3,1,2026/10/07,12:00:01.000,2026/10/07,12:00:01.000,,35000,,,34.0,-118.0,,,0,0,0,0\n"
            "MSG,4,1,1,A1B2C3,1,2026/10/07,12:00:02.000,2026/10/07,12:00:02.000,,,450,90,,,0,,,,,0\n"
            "MSG,3,1,1,A1B2C3,1,2026/10/07,12:00:11.000,2026/10/07,12:00:11.000,,35000,,,34.0,-117.97,,,0,0,0,0\n",
            suffix=".sbs")
        df = sources.load_file(name)
        self.assertEqual(len(df), 2)
        self.assertEqual(set(df["callsign"]), {"TEST123"})
        self.assertEqual(df["speed_kt"].iloc[1], 450)


class AirportFlightTests(unittest.TestCase):
    """Synthetic 30-minute recording around KAFF."""

    def recording(self):
        lat, lon, e = KAFF["lat"], KAFF["lon"], KAFF["elev_ft"]
        return pd.concat([
            # anchors the recording window: 0 .. 1800 s, far from the field
            path("far", 0, 181, lat + 0.5, lon, alt0=30000),
            # departs mid-recording: starts on the field, climbs away north
            path("dep", 600, 40, lat, lon, dlat=0.3 * NM_LAT, alt0=e, dalt=100),
            # arrives mid-recording: comes from 10 nm north, ends on the field
            path("arr", 300, 41, lat + 10 * NM_LAT, lon, dlat=-0.25 * NM_LAT, alt0=e + 4000, dalt=-100),
            # already in the pattern at the start and still there at the end: neither
            path("pat", 0, 181, lat, lon + 0.01, alt0=e + 800),
            # overflies high: not airport traffic at all
            path("ovr", 0, 60, lat - 0.2, lon, dlat=0.4 * NM_LAT, alt0=e + 9000),
        ])

    def test_classifies_departure_arrival_and_skips_overflight(self):
        df = sources.normalize(self.recording())
        out = sources.airport_flights(df, KAFF)
        got = {r.icao24: (r.origin, r.dest) for r in out.drop_duplicates("flight_id").itertuples()}
        self.assertEqual(got["dep"], ("KAFF", ""))
        self.assertEqual(got["arr"], ("", "KAFF"))
        self.assertEqual(got["pat"], ("", ""))  # can't tell: present for the whole recording
        self.assertNotIn("ovr", got)
        self.assertNotIn("far", got)

    def test_aircraft_that_only_taxis_is_not_a_flight(self):
        lat, lon = KAFF["lat"], KAFF["lon"]
        df = sources.normalize(pd.concat([
            path("far", 0, 181, lat + 0.5, lon, alt0=30000),
            path("taxi", 600, 30, lat, lon, dlat=0.0005, alt0=0),   # "ground" altitude, creeping along
        ]))
        self.assertNotIn("taxi", set(sources.airport_flights(df, KAFF)["icao24"]))

    def test_gap_splits_one_aircraft_into_two_flights(self):
        lat, lon, e = KAFF["lat"], KAFF["lon"], KAFF["elev_ft"]
        df = sources.normalize(pd.concat([
            path("far", 0, 361, lat + 0.5, lon, alt0=30000),
            path("tg", 300, 20, lat, lon, alt0=e + 200),
            path("tg", 2000, 20, lat, lon, alt0=e + 200),
        ]))
        out = sources.airport_flights(df, KAFF)
        self.assertEqual(out[out.icao24 == "tg"]["flight_id"].nunique(), 2)


class TowTests(unittest.TestCase):
    def tow_scene(self, tug_offset_nm=0.05, release_after=24):
        """Glider and tug take off together, fly in formation, then the glider turns away."""
        lat, lon, e = KAFF["lat"], KAFF["lon"], KAFF["elev_ft"]
        n = 40
        tug = path("tug", 1000, n, lat, lon, dlat=0.25 * NM_LAT, alt0=e, dalt=80,
                   flight_id="tug-1", type="PA25", callsign="N6516Z")
        gl = path("gli", 1000, n, lat - tug_offset_nm * NM_LAT, lon, dlat=0.25 * NM_LAT, alt0=e, dalt=80,
                  flight_id="gli-1", type="GLIM", callsign="THNDR1")
        # after release the glider heads east instead of north
        k = np.arange(n)
        after = k >= release_after
        gl.loc[after, "lat"] = gl["lat"].iloc[release_after - 1]
        gl.loc[after, "lon"] = lon + (k[after] - release_after + 1) * 0.4 * NM_LAT / np.cos(np.radians(lat))
        other = path("c172", 1000, n, lat + 0.3, lon, dlat=0.25 * NM_LAT, flight_id="c172-1", type="C172")
        return sources.normalize(pd.concat([tug, gl, other])), release_after

    def test_detects_tow_and_release_point(self):
        df, rel = self.tow_scene()
        tows = analysis.detect_tows(df, KAFF)
        self.assertEqual(len(tows), 1)
        tw = tows[0]
        self.assertEqual((tw["glider"], tw["tug"]), ("gli-1", "tug-1"))
        self.assertAlmostEqual(tw["t_release"], 1000 + (rel - 1) * 10, delta=10)
        self.assertAlmostEqual(tw["agl_ft"], (rel - 1) * 80, delta=100)
        self.assertGreaterEqual(tw["tow_s"], 200)

    def test_no_tow_when_aircraft_never_fly_together(self):
        df, _ = self.tow_scene(tug_offset_nm=2.0)
        self.assertEqual(analysis.detect_tows(df, KAFF), [])

    def test_no_gliders_means_no_tows(self):
        df, _ = self.tow_scene()
        df["type"] = "C172"
        self.assertEqual(analysis.detect_tows(df), [])


class ReferenceTests(unittest.TestCase):
    def test_is_glider(self):
        self.assertTrue(reference.is_glider("GLIM"))
        self.assertTrue(reference.is_glider("", category="B1"))
        self.assertTrue(reference.is_glider("", desc="Schleicher ASK-21 Glider"))
        self.assertFalse(reference.is_glider("PA25", "A1", "PIPER PA-25 Pawnee"))

    def test_runways_parsed_from_ourairports_csv(self):
        csv = ('"id","airport_ref","airport_ident","length_ft","width_ft","surface","lighted","closed","le_ident",'
               '"le_latitude_deg","le_longitude_deg","le_elevation_ft","le_heading_degT","le_displaced_threshold_ft",'
               '"he_ident","he_latitude_deg","he_longitude_deg","he_elevation_ft","he_heading_degT",'
               '"he_displaced_threshold_ft"\n'
               '1,1,"KAFF",4501,75,"ASP",0,0,"16C",38.9778,-104.826,6526,169.9,,"34C",38.9656,-104.823,6505,349.9,\n'
               '2,1,"KAFF",1000,75,"ASP",0,1,"09",38.97,-104.82,6528,95,,"27",38.97,-104.81,6572,275,\n'
               '3,2,"KDEN",12000,150,"CON",1,0,"16R",39.8,-104.7,5400,180,,"34L",39.7,-104.7,5400,0,\n')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "runways.csv"
            p.write_text(csv)
            with mock.patch.object(reference, "_cached", return_value=p):
                rws = reference.runways("KAFF")
        self.assertEqual([r["name"] for r in rws], ["16C/34C"])  # closed runway and other airports excluded
        self.assertEqual(rws[0]["ends"][0], [38.9778, -104.826])


class RenderTests(unittest.TestCase):
    def test_payload_maps_tows_to_track_indices_and_routes(self):
        df, _ = TowTests().tow_scene()
        df.loc[df.flight_id == "tug-1", "origin"] = "KAFF"
        tows = analysis.detect_tows(df, KAFF)
        payload = build_payload(df, airport=KAFF, tows=tows)
        tracks = payload["tracks"]
        self.assertEqual(len(tracks), 3)
        tw = payload["tows"][0]
        self.assertEqual(tracks[tw["g"]]["fid"], "gli-1")
        self.assertEqual(tracks[tw["u"]]["fid"], "tug-1")
        self.assertTrue(tracks[tw["g"]]["gl"])
        self.assertEqual({t["fid"]: t["o"] for t in tracks}["tug-1"], "KAFF")

    def test_on_ground_fixes_near_field_use_field_elevation(self):
        from render import ground_to_field_elevation
        lat, lon = KAFF["lat"], KAFF["lon"]
        df = sources.normalize(pd.concat([
            path("ldg", 0, 3, lat, lon, alt0=0),              # on the runway
            path("sea", 0, 3, lat + 1, lon, alt0=0),          # 60 nm away: leave alone
        ]))
        out = ground_to_field_elevation(df, KAFF)
        self.assertEqual(set(out[out.icao24 == "ldg"]["alt_ft"]), {KAFF["elev_ft"]})
        self.assertEqual(set(out[out.icao24 == "sea"]["alt_ft"]), {0})

    def test_no_route_fields_without_origin_dest(self):
        df = sources.normalize(path("a", 0, 5, 39, -105, dlat=0.001))
        self.assertNotIn("o", build_payload(df)["tracks"][0])

    def test_render_html_embeds_valid_data(self):
        df = sources.normalize(pd.concat([path("a", 0, 5, 39, -105, dlat=0.001),
                                          path("b", 5, 5, 39.1, -105, dlat=0.001)]))
        with tempfile.TemporaryDirectory() as d:
            out = render_html(df, Path(d) / "m.html", "Test </script> title", enrich=False)
            html = out.read_text()
        data = json.loads(re.search(r"const DATA = (\{.*?\});\n", html).group(1))
        self.assertEqual(len(data["tracks"]), 2)
        self.assertEqual(data["duration"], 45)
        self.assertNotIn("/*__DATA__*/", html)


if __name__ == "__main__":
    unittest.main()
