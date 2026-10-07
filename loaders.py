"""Load ADS-B datasets from files in many formats, auto-detected from content.

Supported:
  tables     CSV/TSV/TXT (any delimiter), Excel (.xlsx), Parquet; columns matched by name
             (FlightRadar24, OpenSky Impala/Trino, ADS-B Exchange, this tool's exports, ...)
  JSON       readsb/dump1090 aircraft.json snapshots (single or a folder of them), tar1090 /
             ADS-B Exchange trace files, OpenSky REST states/tracks responses, JSON-lines,
             plain lists of records, GeoJSON
  XML        KML (gx:Track or timestamped points), GPX tracks
  text       SBS/BaseStation (port 30003) logs
  wrappers   .gz files, .zip archives, and whole directories (read recursively)

Everything is returned in the normalized schema of `sources.normalize`.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from sources import COLUMNS, FLIGHT_COLUMNS, M_TO_FT, MS_TO_KT, normalize

# --------------------------------------------------------------------------- #
# Column-name matching for tabular data
# --------------------------------------------------------------------------- #
ALIASES = {
    "time": ["time", "timestamp", "ts", "unix_time", "unixtime", "epoch", "seen_time", "datetime", "date_time",
             "utc", "time_utc", "utc_time", "datetime_utc", "date_time_utc", "time (utc)", "time_position",
             "last_contact", "lastposupdate", "mintime"],
    "icao24": ["icao24", "icao", "hex", "icao_hex", "icao_address", "address", "hexid", "mode_s", "modes",
               "mode_s_code", "aircraft_address", "transponder", "aircraft_id"],
    "callsign": ["callsign", "flight", "call_sign", "ident", "flight_number", "flightno", "cs"],
    "lat": ["lat", "latitude", "lat_deg", "latitude_deg"],
    "lon": ["lon", "lng", "long", "longitude", "lon_deg", "longitude_deg"],
    "alt_ft": ["alt_ft", "altitude", "alt", "alt_baro", "altitude_ft", "altitude (ft)", "altitude_feet", "feet",
               "baro_altitude", "baroaltitude", "geoaltitude", "geo_altitude", "alt_geom", "altitude_m", "alt_m"],
    "speed_kt": ["speed_kt", "gs", "ground_speed", "groundspeed", "speed", "speed_kts", "kts", "knots",
                 "gspeed", "velocity"],
    "track_deg": ["track_deg", "track", "heading", "true_track", "direction", "hdg", "course", "cog", "bearing"],
    "reg": ["reg", "registration", "tail", "tail_number", "r"],
    "type": ["type", "aircraft_type", "actype", "icao_type", "typecode", "t"],
    "flight_id": ["flight_id"], "origin": ["origin"], "dest": ["dest", "destination"],
    "desc": ["desc", "description"], "category": ["category"],
}
METRIC_ALT = {"baro_altitude", "baroaltitude", "geoaltitude", "geo_altitude", "altitude_m", "alt_m"}
MS_SPEED = {"velocity"}


def _to_unix(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9:
        med = num.median()
        return num / 1e6 if med > 1e14 else num / 1000 if med > 1e11 else num  # us / ms -> s
    t = pd.to_datetime(s, utc=True, errors="coerce", format="mixed")
    return (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def from_table(raw: pd.DataFrame, source: str = "") -> pd.DataFrame:
    """Map an arbitrary table onto the normalized schema by column name."""
    lower = {str(c).lower().strip(): c for c in raw.columns}
    out, picked = pd.DataFrame(index=raw.index), {}
    for key, names in ALIASES.items():
        for n in names:
            if n in lower:
                out[key], picked[key] = raw[lower[n]], n
                break
    # FlightRadar24-style combined "Position" column: "lat,lon"
    if ("lat" not in out or "lon" not in out) and "position" in lower:
        ll = raw[lower["position"]].astype(str).str.split(",", n=1, expand=True)
        out["lat"], out["lon"] = ll[0], ll[1]
    missing = {"lat", "lon"} - set(out.columns)
    if missing:
        raise ValueError(f"{source}: could not find column(s) {sorted(missing)}; columns are {list(raw.columns)}")
    # separate date + time-of-day columns
    if "date" in lower and picked.get("time") == "time" and pd.to_numeric(out["time"], errors="coerce").isna().all():
        out["time"] = raw[lower["date"]].astype(str) + " " + out["time"].astype(str)
    elif "time" not in out and "date" in lower:
        out["time"] = raw[lower["date"]]
    if "time" not in out:
        raise ValueError(f"{source}: no time column found; columns are {list(raw.columns)}")
    out["time"] = _to_unix(out["time"])
    if "icao24" not in out:
        out["icao24"] = out["callsign"] if "callsign" in out else Path(source).stem or "unknown"
    if "alt_ft" in out:
        alt = pd.to_numeric(out["alt_ft"].replace({"ground": 0, "GROUND": 0}), errors="coerce")
        out["alt_ft"] = alt * M_TO_FT if picked.get("alt_ft") in METRIC_ALT else alt
    if "speed_kt" in out and picked.get("speed_kt") in MS_SPEED:
        out["speed_kt"] = pd.to_numeric(out["speed_kt"], errors="coerce") * MS_TO_KT
    return out


# --------------------------------------------------------------------------- #
# JSON flavours
# --------------------------------------------------------------------------- #
def readsb_rows(data: dict) -> list[dict]:
    """Rows from a readsb/dump1090/tar1090 aircraft.json or an adsb.fi/adsb.lol API response."""
    now = data.get("now") or 0
    now = now / 1000 if now > 1e11 else now
    rows = []
    for ac in data.get("ac") or data.get("aircraft") or []:
        if ac.get("lat") is None or ac.get("lon") is None:
            continue
        alt = ac.get("alt_baro", ac.get("altitude"))
        rows.append({
            "time": round(now - (ac.get("seen_pos") or 0), 1), "icao24": str(ac.get("hex", "")).lstrip("~"),
            "callsign": (ac.get("flight") or "").strip(), "lat": ac["lat"], "lon": ac["lon"],
            "alt_ft": 0 if alt == "ground" else alt, "speed_kt": ac.get("gs", ac.get("speed")),
            "track_deg": ac.get("track"), "type": ac.get("t", ""), "reg": ac.get("r", ""),
            "desc": ac.get("desc", ""), "category": ac.get("category", ""),
        })
    return rows


def _tar1090_trace(d: dict) -> pd.DataFrame:
    """tar1090 / ADS-B Exchange trace file: points are offsets from `timestamp`."""
    icao, t0 = str(d["icao"]).lstrip("~").lower(), float(d["timestamp"])
    rows, leg, cs = [], 0, ""
    for p in d.get("trace", []):
        flags = p[6] if len(p) > 6 and isinstance(p[6], int) else 0
        if flags & 2 and rows:   # "new leg" flag: start a new flight
            leg += 1
        details = p[8] if len(p) > 8 and isinstance(p[8], dict) else {}
        cs = (details.get("flight") or cs).strip()
        alt = p[3]
        rows.append({"time": t0 + p[0], "icao24": icao, "callsign": cs, "lat": p[1], "lon": p[2],
                     "alt_ft": 0 if alt == "ground" else alt, "speed_kt": p[4] if len(p) > 4 else None,
                     "track_deg": p[5] if len(p) > 5 else None, "flight_id": f"{icao}-{leg}",
                     "reg": d.get("r", ""), "type": d.get("t", ""), "desc": d.get("desc", "")})
    return pd.DataFrame(rows)


def _opensky_states(d: dict) -> pd.DataFrame:
    rows = [{"time": s[3] or d.get("time"), "icao24": s[0], "callsign": (s[1] or "").strip(), "lon": s[5], "lat": s[6],
             "alt_ft": None if s[7] is None else s[7] * M_TO_FT, "speed_kt": None if s[9] is None else s[9] * MS_TO_KT,
             "track_deg": s[10]} for s in d.get("states") or []]
    return pd.DataFrame(rows)


def _opensky_track(d: dict) -> pd.DataFrame:
    icao = d["icao24"]
    return pd.DataFrame([{"time": t, "icao24": icao, "callsign": (d.get("callsign") or "").strip(), "lat": la,
                          "lon": lo, "alt_ft": None if a is None else a * M_TO_FT, "track_deg": trk,
                          "flight_id": f"{icao}-{int(d.get('startTime') or 0)}"}
                         for t, la, lo, a, trk, *_ in d.get("path", [])])


def _geojson(d: dict, source: str) -> pd.DataFrame:
    frames = []
    for n, f in enumerate(d.get("features", [])):
        props, geom = f.get("properties") or {}, f.get("geometry") or {}
        name = props.get("callsign") or props.get("name") or f"{Path(source).stem}-{n}"
        icao = str(props.get("icao24") or props.get("icao") or props.get("hex") or name).lower()
        base = {"icao24": icao, "callsign": props.get("callsign") or props.get("name") or "",
                "reg": props.get("registration") or props.get("reg") or "", "type": props.get("type") or "",
                "origin": props.get("origin") or "", "dest": props.get("destination") or props.get("dest") or ""}
        if geom.get("type") in ("LineString", "MultiLineString"):
            lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
            times = props.get("coordTimes") or props.get("times") or []
            times = times if geom["type"] == "MultiLineString" else [times]
            for k, (coords, ts) in enumerate(zip(lines, times)):
                spd, trk = props.get("speed_kt") or [None] * len(coords), props.get("track_deg") or [None] * len(coords)
                frames.append(pd.DataFrame([{**base, "time": t, "lon": c[0], "lat": c[1],
                                             "alt_ft": c[2] * M_TO_FT if len(c) > 2 and c[2] is not None else None,
                                             "speed_kt": s, "track_deg": h, "flight_id": f"{icao}-{n}-{k}"}
                                            for c, t, s, h in zip(coords, ts, spd, trk)]))
        elif geom.get("type") == "Point":
            c = geom["coordinates"]
            frames.append(from_table(pd.DataFrame([{**props, "lon": c[0], "lat": c[1],
                                                    **({"alt_m": c[2]} if len(c) > 2 and "alt_ft" not in props and
                                                       "altitude" not in props else {})}]), source))
    if not frames:
        raise ValueError(f"{source}: GeoJSON has no timestamped LineStrings or Points")
    df = pd.concat(frames, ignore_index=True)
    df["time"] = _to_unix(df["time"])
    return df


def from_json(d, source: str = "") -> pd.DataFrame:
    if isinstance(d, list):
        if d and all(isinstance(x, dict) and ("aircraft" in x or "ac" in x) for x in d):
            return pd.DataFrame([r for x in d for r in readsb_rows(x)])
        return from_table(pd.json_normalize(d), source)
    if not isinstance(d, dict):
        raise ValueError(f"{source}: unrecognised JSON")
    if "trace" in d and "icao" in d:
        return _tar1090_trace(d)
    if "aircraft" in d or ("ac" in d and isinstance(d["ac"], list)):
        return pd.DataFrame(readsb_rows(d))
    if "states" in d:
        return _opensky_states(d)
    if "path" in d and "icao24" in d:
        return _opensky_track(d)
    if d.get("type") == "FeatureCollection":
        return _geojson(d, source)
    for key in ("data", "results", "positions", "flights", "records", "rows"):
        if isinstance(d.get(key), list):
            return from_table(pd.json_normalize(d[key]), source)
    raise ValueError(f"{source}: unrecognised JSON structure (keys: {list(d)[:8]})")


# --------------------------------------------------------------------------- #
# XML flavours
# --------------------------------------------------------------------------- #
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _kml(root: ET.Element, source: str) -> pd.DataFrame:
    rows = []
    for n, pm in enumerate(e for e in root.iter() if _local(e.tag) == "Placemark"):
        name = next((e.text or "" for e in pm if _local(e.tag) == "name"), "").strip() or f"{Path(source).stem}-{n}"
        desc = next((e.text or "" for e in pm.iter() if _local(e.tag) == "description"), "")
        hexid = re.match(r"\s*([0-9a-fA-F]{6})\b", desc)
        icao = hexid.group(1).lower() if hexid else name.lower()
        for k, track in enumerate(e for e in pm.iter() if _local(e.tag) == "Track"):
            whens = [e.text for e in track if _local(e.tag) == "when"]
            coords = [e.text.split() for e in track if _local(e.tag) == "coord"]
            for w, c in zip(whens, coords):
                rows.append({"time": w, "icao24": icao, "callsign": name, "lon": float(c[0]), "lat": float(c[1]),
                             "alt_ft": float(c[2]) * M_TO_FT if len(c) > 2 else None, "flight_id": f"{icao}-{n}-{k}"})
        point = next((e for e in pm.iter() if _local(e.tag) == "Point"), None)
        when = next((e.text for e in pm.iter() if _local(e.tag) == "when"), None)
        if point is not None and when and not any(_local(e.tag) == "Track" for e in pm.iter()):
            c = next(e.text for e in point.iter() if _local(e.tag) == "coordinates").strip().split(",")
            rows.append({"time": when, "icao24": icao, "callsign": name, "lon": float(c[0]), "lat": float(c[1]),
                         "alt_ft": float(c[2]) * M_TO_FT if len(c) > 2 else None})
    if not rows:
        raise ValueError(f"{source}: KML has no gx:Track or timestamped points (plain LineStrings carry no times)")
    df = pd.DataFrame(rows)
    df["time"] = _to_unix(df["time"])
    return df


def _gpx(root: ET.Element, source: str) -> pd.DataFrame:
    rows = []
    for n, trk in enumerate(e for e in root.iter() if _local(e.tag) == "trk"):
        name = next((e.text or "" for e in trk if _local(e.tag) == "name"), "").strip() or f"{Path(source).stem}-{n}"
        desc = next((e.text or "" for e in trk if _local(e.tag) == "desc"), "")
        hexid = re.match(r"\s*([0-9a-fA-F]{6})\b", desc)
        icao = hexid.group(1).lower() if hexid else name.lower()
        for pt in (e for e in trk.iter() if _local(e.tag) == "trkpt"):
            vals = {_local(e.tag): e.text for e in pt}
            rows.append({"time": vals.get("time"), "icao24": icao, "callsign": name,
                         "lat": float(pt.get("lat")), "lon": float(pt.get("lon")),
                         "alt_ft": float(vals["ele"]) * M_TO_FT if vals.get("ele") else None,
                         "flight_id": f"{icao}-{n}"})
    if not rows:
        raise ValueError(f"{source}: GPX has no track points")
    df = pd.DataFrame(rows)
    df["time"] = _to_unix(df["time"])
    return df


# --------------------------------------------------------------------------- #
# SBS / BaseStation
# --------------------------------------------------------------------------- #
def from_sbs(text: str) -> pd.DataFrame:
    """MSG,<type>,...,<date>,<time>,...,callsign,alt,gs,trk,lat,lon,..."""
    rows = []
    for line in text.splitlines():
        p = line.strip().split(",")
        if len(p) < 16 or p[0] != "MSG":
            continue
        try:
            ts = pd.Timestamp(f"{p[6]} {p[7]}", tz="UTC").timestamp()
        except ValueError:
            continue
        rows.append({"time": ts, "icao24": p[4], "callsign": p[10].strip() or None, "alt_ft": p[11] or None,
                     "speed_kt": p[12] or None, "track_deg": p[13] or None, "lat": p[14] or None, "lon": p[15] or None})
    df = pd.DataFrame(rows, columns=COLUMNS)
    # Position and velocity arrive in separate messages; carry the latest values forward.
    df = df.sort_values(["icao24", "time"])
    for c in ["callsign", "alt_ft", "speed_kt", "track_deg"]:
        df[c] = df.groupby("icao24")[c].ffill()
    return df


# --------------------------------------------------------------------------- #
# Detection and entry points
# --------------------------------------------------------------------------- #
SKIP_SUFFIXES = {".html", ".htm", ".md", ".py", ".png", ".jpg", ".jpeg", ".pdf", ".ds_store"}


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_bytes(raw: bytes, name: str) -> tuple[pd.DataFrame, str]:
    """Detect the format of one file's content and return (raw rows, format name)."""
    suffix = Path(name).suffix.lower()
    if raw[:2] == b"\x1f\x8b":
        return parse_bytes(gzip.decompress(raw), name[:-3] if name.endswith(".gz") else name)
    if raw[:4] == b"PAR1" or suffix in (".parquet", ".pq"):
        return from_table(pd.read_parquet(io.BytesIO(raw)), name), "parquet"
    if raw[:2] == b"PK" and suffix in (".xlsx", ".xlsm"):
        return from_table(pd.read_excel(io.BytesIO(raw)), name), "excel"
    if raw[:2] == b"PK":
        raise ValueError("zip archives are expanded by load_path, not parse_bytes")
    text = _decode(raw)
    head = text.lstrip()[:2000]
    if head.startswith(("{", "[")):
        try:
            d = json.loads(text)
        except json.JSONDecodeError:   # JSON lines: one object per line
            recs = [json.loads(l) for l in text.splitlines() if l.strip().startswith("{")]
            if recs and all("aircraft" in r or "ac" in r for r in recs):
                return pd.DataFrame([x for r in recs for x in readsb_rows(r)]), "readsb json-lines"
            return from_table(pd.json_normalize(recs), name), "json-lines"
        df = from_json(d, name)
        kind = ("tar1090 trace" if isinstance(d, dict) and "trace" in d else
                "readsb aircraft.json" if isinstance(d, dict) and ("aircraft" in d or "ac" in d) else
                "opensky json" if isinstance(d, dict) and ("states" in d or "path" in d) else
                "geojson" if isinstance(d, dict) and d.get("type") == "FeatureCollection" else "json")
        return df, kind
    if head.startswith("<"):
        root = ET.fromstring(raw)
        tag = _local(root.tag).lower()
        if tag == "kml":
            return _kml(root, name), "kml"
        if tag == "gpx":
            return _gpx(root, name), "gpx"
        raise ValueError(f"{name}: unsupported XML root <{tag}>")
    first = next((l for l in text.splitlines() if l.strip()), "")
    if first.startswith("MSG,") or suffix in (".sbs", ".basestation"):
        return from_sbs(text), "sbs"
    sep = "\t" if first.count("\t") > first.count(",") else ";" if first.count(";") > first.count(",") else ","
    return from_table(pd.read_csv(io.StringIO(text), sep=sep, low_memory=False), name), "table"


def load_path(path: str | Path, verbose: bool = True) -> pd.DataFrame:
    """Load a file, a .zip archive or a whole directory into the normalized schema."""
    path = Path(path)
    parts: list[tuple[pd.DataFrame, str, str]] = []
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file() and not p.name.startswith(".")
                       and p.suffix.lower() not in SKIP_SUFFIXES)
        items = [(str(p.relative_to(path)), p.read_bytes) for p in files]
    elif zipfile.is_zipfile(path) and path.suffix.lower() not in (".xlsx", ".xlsm"):
        zf = zipfile.ZipFile(path)
        items = [(n, (lambda n=n: zf.read(n))) for n in zf.namelist()
                 if not n.endswith("/") and not Path(n).name.startswith(".")
                 and Path(n).suffix.lower() not in SKIP_SUFFIXES]
    else:
        items = [(path.name, path.read_bytes)]
    errors = []
    for name, read in items:
        try:
            df, kind = parse_bytes(read(), name)
            parts.append((df, kind, name))
        except Exception as e:  # keep going through a directory; report at the end
            errors.append(f"{name}: {e}")
    if not parts:
        raise ValueError(f"{path}: nothing loadable" + (":\n  " + "\n  ".join(errors[:10]) if errors else ""))
    if verbose:
        kinds = pd.Series([k for _, k, _ in parts]).value_counts()
        summary = ", ".join(f"{k} ×{v}" for k, v in kinds.items())
        skipped = f", {len(errors)} skipped" if errors else ""
        print(f"  {path.name}: {len(parts)} file(s) [{summary}]{skipped}", file=sys.stderr)
        for e in errors[:5]:
            print(f"    skipped {e}", file=sys.stderr)
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    return normalize(df)


def load_file(path: str | Path) -> pd.DataFrame:
    return load_path(path, verbose=False)
