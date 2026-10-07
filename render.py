"""Turn a normalized track DataFrame into a self-contained HTML playback map."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).with_name("template.html")


def _num(v, nd=None):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return round(float(v), nd) if nd else int(round(float(v)))


def build_payload(df: pd.DataFrame, min_points: int = 2, airport: dict | None = None) -> dict:
    t0 = int(df["time"].min())
    key = "flight_id" if "flight_id" in df.columns else "icao24"
    has_route = {"origin", "dest"} <= set(df.columns) and (df[["origin", "dest"]].fillna("") != "").any().any()
    tracks = []
    for _, g in df.groupby(key, sort=False):
        if len(g) < min_points:
            continue
        pts = [[_num(r.time - t0, 1), round(r.lat, 5), round(r.lon, 5),
                _num(r.alt_ft), _num(r.speed_kt), _num(r.track_deg)]
               for r in g.itertuples(index=False)]
        cs = next((c for c in g["callsign"] if c), "")
        tr = {"id": g["icao24"].iloc[0], "cs": cs, "pts": pts}
        if has_route:
            tr["o"], tr["d"] = g["origin"].iloc[0] or "", g["dest"].iloc[0] or ""
        tracks.append(tr)
    if not tracks:
        raise ValueError("no aircraft with enough position fixes to draw")
    tracks.sort(key=lambda tr: tr["pts"][0][0])
    return {"t0": t0, "duration": int(math.ceil(df["time"].max() - t0)), "tracks": tracks,
            "airport": airport}


def render_html(df: pd.DataFrame, out: Path, title: str = "ADS-B Playback",
                airport: dict | None = None) -> Path:
    payload = build_payload(df, airport=airport)
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", data).replace("__TITLE__", title)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out
