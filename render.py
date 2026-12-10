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


def ground_to_field_elevation(df: pd.DataFrame, airport: dict, radius_nm: float = 3.0) -> pd.DataFrame:
    """ADS-B reports "on ground" instead of an altitude; loaders store that as 0 ft. Near a field
    that isn't at sea level, 0 ft would draw a fake dive, so put those fixes at field elevation."""
    from sources import _haversine_nm
    near = _haversine_nm(airport["lat"], airport["lon"], df["lat"].to_numpy(), df["lon"].to_numpy()) <= radius_nm
    ground = near & (df["alt_ft"] == 0).to_numpy()
    if not ground.any():
        return df
    df = df.copy()
    df.loc[ground, "alt_ft"] = airport["elev_ft"]
    return df


def build_payload(df: pd.DataFrame, min_points: int = 2, airport: dict | None = None,
                  tows: list[dict] | None = None, overlays: dict | None = None) -> dict:
    from reference import is_glider

    t0 = int(df["time"].min())
    key = "flight_id" if "flight_id" in df.columns else "icao24"
    has_route = {"origin", "dest"} <= set(df.columns) and (df[["origin", "dest"]].fillna("") != "").any().any()
    first = lambda g, c: str(g[c].iloc[0]) if c in g.columns and pd.notna(g[c].iloc[0]) else ""
    tracks = []
    for fid, g in df.groupby(key, sort=False):
        if len(g) < min_points:
            continue
        pts = [[_num(r.time - t0, 1), round(r.lat, 5), round(r.lon, 5),
                _num(r.alt_ft), _num(r.speed_kt), _num(r.track_deg)]
               for r in g.itertuples(index=False)]
        cs = next((c for c in g["callsign"] if c), "")
        tr = {"fid": str(fid), "id": g["icao24"].iloc[0], "cs": cs, "pts": pts,
              "ty": first(g, "type"), "reg": first(g, "reg"), "desc": first(g, "desc")}
        tr["gl"] = is_glider(tr["ty"], first(g, "category"), tr["desc"])
        if has_route:
            tr["o"], tr["d"] = first(g, "origin"), first(g, "dest")
        tracks.append(tr)
    if not tracks:
        raise ValueError("no aircraft with enough position fixes to draw")
    tracks.sort(key=lambda tr: tr["pts"][0][0])

    index = {tr["fid"]: i for i, tr in enumerate(tracks)}
    tow_out = [{"g": index[t["glider"]], "u": index[t["tug"]],
                "ts": round(t["t_start"] - t0, 1), "tr": round(t["t_release"] - t0, 1),
                "lat": round(t["lat"], 5), "lon": round(t["lon"], 5),
                "alt": _num(t["alt_ft"]), "agl": _num(t["agl_ft"]), "dur": _num(t["tow_s"])}
               for t in (tows or []) if t["glider"] in index and t["tug"] in index]
    return {"t0": t0, "duration": int(math.ceil(df["time"].max() - t0)), "tracks": tracks,
            "airport": airport, "tows": tow_out, "overlays": overlays}


def render_html(df: pd.DataFrame, out: Path, title: str = "ADS-B Playback",
                airport: dict | None = None, enrich: bool = True, with_overlays: bool = True) -> Path:
    """Write the HTML map. With `enrich`, aircraft types are looked up and aerotows detected;
    with `with_overlays` and an airport, runways, range rings and airspace are drawn."""
    tows, ov = None, None
    if airport:
        df = ground_to_field_elevation(df, airport)
    if enrich:
        import analysis
        import reference
        df = reference.enrich_aircraft(df)
        tows = analysis.detect_tows(df, airport) if "flight_id" in df.columns else None
        if tows:
            print(f"  detected {len(tows)} aerotow(s)")
    if with_overlays and airport:
        import reference
        ov = reference.overlays(airport)
    payload = build_payload(df, airport=airport, tows=tows, overlays=ov)
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", data).replace("__TITLE__", title)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
