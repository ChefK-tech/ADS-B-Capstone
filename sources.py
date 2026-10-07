"""Data sources for ADS-B tracks.

Every fetcher/loader returns a pandas DataFrame in the normalized schema:
    time (unix s), icao24, callsign, lat, lon, alt_ft, speed_kt, track_deg
plus optional per-flight columns: flight_id (defaults to icao24), origin, dest,
and per-aircraft columns: type (ICAO designator), reg, desc, category (ADS-B emitter category)
"""
from __future__ import annotations

import math
import os
import sys
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

COLUMNS = ["time", "icao24", "callsign", "lat", "lon", "alt_ft", "speed_kt", "track_deg"]
FLIGHT_COLUMNS = ["flight_id", "origin", "dest", "type", "reg", "desc", "category"]
_TEXT_COLUMNS = ["origin", "dest", "type", "reg", "desc", "category"]
M_TO_FT = 3.28084
MS_TO_KT = 1.943844
MAX_SPEED_KT = 1000  # anything faster between consecutive fixes is a bad position

ADSBLOL_URL = "https://api.adsb.lol/v2/point/{lat}/{lon}/{radius}"
OPENSKY_STATES_URL = "https://opensky-network.org/api/states/all"
OPENSKY_TRACK_URL = "https://opensky-network.org/api/tracks/all"

session = requests.Session()
session.headers["User-Agent"] = "adsb-playback/1.0"


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
def _haversine_nm(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 3440.065 * np.arcsin(np.sqrt(a))


def _drop_outliers(g: pd.DataFrame) -> pd.DataFrame:
    """Iteratively drop fixes implying impossible speed from the previous kept fix."""
    if len(g) < 2:
        return g
    t, la, lo = g["time"].to_numpy(), g["lat"].to_numpy(), g["lon"].to_numpy()
    keep = [0]
    for i in range(1, len(g)):
        j = keep[-1]
        dt = t[i] - t[j]
        if dt <= 0:
            continue
        if _haversine_nm(la[j], lo[j], la[i], lo[i]) / (dt / 3600) <= MAX_SPEED_KT:
            keep.append(i)
    return g.iloc[keep]


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    for c in COLUMNS + FLIGHT_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[COLUMNS + FLIGHT_COLUMNS].copy()
    df["icao24"] = df["icao24"].astype(str).str.strip().str.lower()
    df["callsign"] = df["callsign"].fillna("").astype(str).str.strip()
    df["flight_id"] = df["flight_id"].where(df["flight_id"].notna() & (df["flight_id"] != ""), df["icao24"])
    df["flight_id"] = df["flight_id"].astype(str)
    for c in _TEXT_COLUMNS:
        df[c] = df[c].fillna("").astype(str).str.strip()
    for c in ["time", "lat", "lon", "alt_ft", "speed_kt", "track_deg"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["time", "lat", "lon"])
    df = df[df["lat"].between(-90, 90) & df["lon"].between(-180, 180)]
    df = df.sort_values(["flight_id", "time"]).drop_duplicates(["flight_id", "time"])
    if not df.empty:
        df = pd.concat([_drop_outliers(g) for _, g in df.groupby("flight_id", sort=False)])

    # Fill missing speed from consecutive positions.
    g = df.groupby("flight_id")
    dist = _haversine_nm(g["lat"].shift(), g["lon"].shift(), df["lat"], df["lon"])
    dt = df["time"] - g["time"].shift()
    derived = (dist / (dt / 3600)).where(dt > 0)
    df["speed_kt"] = df["speed_kt"].fillna(derived.round(0))

    # Fill callsign/type etc. per flight (most snapshots repeat them, some omit them).
    for c in ["callsign", "type", "reg", "desc", "category"]:
        df[c] = df.groupby("flight_id")[c].transform(lambda s: s.replace("", np.nan).ffill().bfill().fillna(""))
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# adsb.lol live recorder
# --------------------------------------------------------------------------- #
def _adsblol_snapshot(lat: float, lon: float, radius_nm: float) -> pd.DataFrame:
    r = session.get(ADSBLOL_URL.format(lat=lat, lon=lon, radius=math.ceil(radius_nm)), timeout=20)
    r.raise_for_status()
    data = r.json()
    now = data.get("now", _time.time() * 1000) / 1000
    rows = []
    for ac in data.get("ac", []):
        if "lat" not in ac or "lon" not in ac:
            continue
        alt = ac.get("alt_baro")
        rows.append({
            "time": round(now - ac.get("seen_pos", 0), 1),
            "icao24": ac.get("hex", "").lstrip("~"),
            "callsign": ac.get("flight", "") or ac.get("r", ""),
            "lat": ac["lat"],
            "lon": ac["lon"],
            "alt_ft": 0 if alt == "ground" else alt,
            "speed_kt": ac.get("gs"),
            "track_deg": ac.get("track"),
            "type": ac.get("t", ""),
            "reg": ac.get("r", ""),
            "desc": ac.get("desc", ""),
            "category": ac.get("category", ""),
        })
    return pd.DataFrame(rows, columns=COLUMNS + FLIGHT_COLUMNS)


def record_adsblol(lat: float, lon: float, radius_nm: float, minutes: float,
                   interval: float, out: Path) -> pd.DataFrame:
    """Poll adsb.lol around (lat, lon) and append snapshots to `out` as they arrive."""
    radius_nm = min(radius_nm, 250)
    end = _time.time() + minutes * 60
    frames, n = [], 0
    out.parent.mkdir(parents=True, exist_ok=True)
    while True:
        t0 = _time.time()
        try:
            snap = _adsblol_snapshot(lat, lon, radius_nm)
            snap.to_csv(out, mode="w" if n == 0 else "a", header=n == 0, index=False)
            frames.append(snap)
            n += 1
            remaining = max(0, end - t0)
            print(f"\r  snapshot {n}: {len(snap):3d} aircraft  ({remaining/60:4.1f} min left)",
                  end="", file=sys.stderr, flush=True)
        except requests.RequestException as e:
            print(f"\n  request failed ({e}); retrying", file=sys.stderr)
        if t0 + interval >= end:
            break
        _time.sleep(max(0, interval - (_time.time() - t0)))
    print(file=sys.stderr)
    return normalize(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame(columns=COLUMNS + FLIGHT_COLUMNS)


# --------------------------------------------------------------------------- #
# OpenSky: snapshot a bbox, then pull each aircraft's flight track
# --------------------------------------------------------------------------- #
OPENSKY_TOKEN_URL = ("https://auth.opensky-network.org/auth/realms/opensky-network"
                     "/protocol/openid-connect/token")
_token: dict = {}


def _opensky_headers() -> dict:
    """Bearer token from OPENSKY_CLIENT_ID/OPENSKY_CLIENT_SECRET (API client from your OpenSky account)."""
    cid, secret = os.environ.get("OPENSKY_CLIENT_ID"), os.environ.get("OPENSKY_CLIENT_SECRET")
    if not (cid and secret):
        return {}
    if _token.get("exp", 0) < _time.time() + 30:
        r = session.post(OPENSKY_TOKEN_URL, data={"grant_type": "client_credentials",
                                                   "client_id": cid, "client_secret": secret}, timeout=30)
        r.raise_for_status()
        tok = r.json()
        _token.update(value=tok["access_token"], exp=_time.time() + tok.get("expires_in", 1800))
    return {"Authorization": f"Bearer {_token['value']}"}


def _opensky_auth():
    user, pw = os.environ.get("OPENSKY_USER"), os.environ.get("OPENSKY_PASS")
    return (user, pw) if user and pw else None


def _opensky_get(url, params):
    headers = _opensky_headers()
    r = session.get(url, params=params, headers=headers, auth=None if headers else _opensky_auth(), timeout=30)
    if r.status_code == 429:
        raise RuntimeError("OpenSky rate limit hit (anonymous users get ~400 credits/day). "
                           "Wait, set OPENSKY_CLIENT_ID/OPENSKY_CLIENT_SECRET, or record live instead.")
    if r.status_code == 403 and "historical" in r.text:
        raise RuntimeError("OpenSky only gives anonymous users flights from about the last day. "
                           "Use a shorter --hours, set OPENSKY_CLIENT_ID/OPENSKY_CLIENT_SECRET, "
                           "or record live instead.")
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def fetch_opensky(bbox: tuple[float, float, float, float], max_aircraft: int = 40,
                  airborne_only: bool = True) -> pd.DataFrame:
    """bbox = (lat_min, lon_min, lat_max, lon_max). Returns tracks of the current flights
    of aircraft currently in the box (from takeoff/first contact up to now)."""
    lamin, lomin, lamax, lomax = bbox
    states = _opensky_get(OPENSKY_STATES_URL,
                          {"lamin": lamin, "lomin": lomin, "lamax": lamax, "lomax": lomax})
    states = (states or {}).get("states") or []
    if airborne_only:
        states = [s for s in states if not s[8]]
    # state vector: 0 icao24, 1 callsign, 9 velocity m/s, 10 true_track
    meta = {s[0]: {"callsign": (s[1] or "").strip(), "speed": s[9]} for s in states}
    icaos = list(meta)[:max_aircraft]
    print(f"  {len(states)} aircraft in box; fetching {len(icaos)} tracks", file=sys.stderr)

    rows = []
    for i, icao in enumerate(icaos, 1):
        print(f"\r  track {i}/{len(icaos)} {icao}", end="", file=sys.stderr, flush=True)
        try:
            tr = _opensky_get(OPENSKY_TRACK_URL, {"icao24": icao, "time": 0})
        except requests.RequestException as e:
            print(f"\n  {icao}: {e}", file=sys.stderr)
            continue
        if not tr:
            continue
        cs = (tr.get("callsign") or meta[icao]["callsign"] or "").strip()
        # path entry: [time, lat, lon, baro_alt_m, true_track, on_ground]
        for t, la, lo, alt_m, trk, _ in tr.get("path", []):
            rows.append({"time": t, "icao24": icao, "callsign": cs, "lat": la, "lon": lo,
                         "alt_ft": None if alt_m is None else round(alt_m * M_TO_FT),
                         "speed_kt": None, "track_deg": trk})
    print(file=sys.stderr)
    return normalize(pd.DataFrame(rows, columns=COLUMNS))


# --------------------------------------------------------------------------- #
# Airfields: flights that departed from or arrived at an airport
# --------------------------------------------------------------------------- #
AIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
AIRPORTS_CACHE = Path(__file__).with_name("data") / "airports.csv"
OPENSKY_FLIGHTS_URL = "https://opensky-network.org/api/flights/{kind}"


def lookup_airport(code: str) -> dict:
    """Find an airport by ICAO/GPS/IATA/local code in the OurAirports database (cached in data/)."""
    if not AIRPORTS_CACHE.exists() or _time.time() - AIRPORTS_CACHE.stat().st_mtime > 90 * 86400:
        print("  downloading airport database (OurAirports, ~12 MB)...", file=sys.stderr)
        r = session.get(AIRPORTS_URL, timeout=120)
        r.raise_for_status()
        AIRPORTS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        AIRPORTS_CACHE.write_bytes(r.content)
    ap = pd.read_csv(AIRPORTS_CACHE, keep_default_na=False, dtype=str)
    code = code.strip().upper()
    for col in ("icao_code", "ident", "gps_code", "iata_code", "local_code"):
        hit = ap[ap[col].str.upper() == code]
        if len(hit):
            row = hit.iloc[0]
            return {"icao": row["ident"], "name": row["name"],
                    "lat": float(row["latitude_deg"]), "lon": float(row["longitude_deg"]),
                    "elev_ft": float(row["elevation_ft"] or 0)}
    raise ValueError(f"airport {code!r} not found in OurAirports")


def fetch_airport_opensky(airport: dict, hours: float, max_flights: int = 100) -> pd.DataFrame:
    """Flights OpenSky lists as departing from or arriving at the airport in the last `hours`,
    each with its full flight path. Anonymous access only covers roughly the current day, and
    OpenSky usually assigns arrival airports only after a flight has ended."""
    code = airport["icao"]
    end = int(_time.time())
    begin = end - int(hours * 3600)
    flights: dict[tuple, dict] = {}
    for kind in ("departure", "arrival"):
        for b in range(begin, end, 86400):  # API caps the interval per request
            res = _opensky_get(OPENSKY_FLIGHTS_URL.format(kind=kind),
                               {"airport": code, "begin": b, "end": min(b + 86400, end)}) or []
            for f in res:
                cur = flights.setdefault((f["icao24"], f["firstSeen"]), f)
                for k, v in f.items():  # merge departure/arrival records of the same flight
                    if cur.get(k) is None and v is not None:
                        cur[k] = v
    ordered = sorted(flights.values(), key=lambda f: f["firstSeen"], reverse=True)
    n_dep = sum(f.get("estDepartureAirport") == code for f in ordered)
    n_arr = sum(f.get("estArrivalAirport") == code for f in ordered)
    print(f"  OpenSky lists {len(ordered)} flights ({n_dep} departures, {n_arr} arrivals); "
          f"fetching {min(len(ordered), max_flights)} tracks", file=sys.stderr)

    rows, seen_tracks = [], set()
    todo = ordered[:max_flights]
    for i, f in enumerate(todo, 1):
        cs = (f.get("callsign") or "").strip()
        print(f"\r  track {i}/{len(todo)} {cs or f['icao24']:<8}", end="", file=sys.stderr, flush=True)
        try:
            tr = _opensky_get(OPENSKY_TRACK_URL, {"icao24": f["icao24"], "time": f["firstSeen"]})
        except requests.RequestException as e:
            print(f"\n  {f['icao24']}: {e}", file=sys.stderr)
            continue
        if not tr or not tr.get("path"):
            continue
        key = (f["icao24"], int(tr["startTime"]))
        if key in seen_tracks:
            continue
        seen_tracks.add(key)
        fid = f"{f['icao24']}-{key[1]}"
        for t, la, lo, alt_m, trk, _ in tr["path"]:
            rows.append({"time": t, "icao24": f["icao24"], "callsign": cs or (tr.get("callsign") or "").strip(),
                         "lat": la, "lon": lo, "alt_ft": None if alt_m is None else round(alt_m * M_TO_FT),
                         "speed_kt": None, "track_deg": trk, "flight_id": fid,
                         "origin": f.get("estDepartureAirport") or "", "dest": f.get("estArrivalAirport") or ""})
    print(file=sys.stderr)
    return normalize(pd.DataFrame(rows, columns=COLUMNS + FLIGHT_COLUMNS))


def airport_flights(df: pd.DataFrame, airport: dict, near_nm: float = 4.0, agl_ft: float = 2000,
                    gap_s: float = 600) -> pd.DataFrame:
    """Split recorded positions into flights and keep the ones that were low near the airport.
    origin/dest are set to the airport when a flight starts/ends low near it."""
    code, elev = airport["icao"], airport["elev_ft"]
    # Aircraft already present when recording started (or still there when it stopped) can't be
    # said to have departed (or arrived) during it, so only count edges well inside the window.
    rec_start, rec_end, margin = df["time"].min(), df["time"].max(), 60
    keep = []
    for icao, g in df.sort_values("time").groupby("icao24"):
        for _, f in g.groupby((g["time"].diff() > gap_s).cumsum()):
            dist = _haversine_nm(airport["lat"], airport["lon"], f["lat"].to_numpy(), f["lon"].to_numpy())
            low = (dist <= near_nm) & (f["alt_ft"].fillna(1e9).to_numpy() - elev <= agl_ft)
            if not low.any():
                continue
            f = f.copy()
            f["flight_id"] = f"{icao}-{int(f['time'].iloc[0])}"
            f["origin"] = code if low[:3].any() and f["time"].iloc[0] > rec_start + margin else ""
            f["dest"] = code if low[-3:].any() and f["time"].iloc[-1] < rec_end - margin else ""
            keep.append(f)
    if not keep:
        return pd.DataFrame(columns=COLUMNS + FLIGHT_COLUMNS)
    return normalize(pd.concat(keep, ignore_index=True))


# --------------------------------------------------------------------------- #
# Local files
# --------------------------------------------------------------------------- #
ALIASES = {
    "time": ["time", "timestamp", "ts", "unix_time", "epoch", "seen_time", "datetime", "date_time",
             "utc", "time_position", "last_contact"],
    "icao24": ["icao24", "icao", "hex", "icao_hex", "mode_s", "modes", "transponder", "aircraft_id"],
    "callsign": ["callsign", "flight", "call_sign", "ident", "registration"],
    "lat": ["lat", "latitude"],
    "lon": ["lon", "lng", "long", "longitude"],
    "alt_ft": ["alt_ft", "altitude", "alt", "alt_baro", "baro_altitude", "altitude_ft", "geoaltitude",
               "alt_geom"],
    "speed_kt": ["speed_kt", "gs", "ground_speed", "groundspeed", "speed", "velocity"],
    "track_deg": ["track_deg", "track", "heading", "true_track", "direction", "hdg"],
}


def _to_unix(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9:
        return num / 1000 if num.median() > 1e11 else num  # ms -> s
    return pd.to_datetime(s, utc=True, errors="coerce").astype("int64") / 1e9


def load_csv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    lower = {c.lower().strip(): c for c in raw.columns}
    out = pd.DataFrame()
    for key, names in ALIASES.items():
        for n in names:
            if n in lower:
                out[key] = raw[lower[n]]
                break
    missing = {"lat", "lon"} - set(out.columns)
    if missing:
        raise ValueError(f"{path}: could not find column(s) {missing}; columns are {list(raw.columns)}")
    if "time" not in out:
        raise ValueError(f"{path}: no time column found; columns are {list(raw.columns)}")
    for c in FLIGHT_COLUMNS:  # round-trip our own CSVs
        if c in lower:
            out[c] = raw[lower[c]]
    out["time"] = _to_unix(out["time"])
    if "icao24" not in out:
        out["icao24"] = out.get("callsign", "unknown")
    # Heuristics for metric sources (OpenSky exports use metres and m/s).
    alt_col = next((lower[n] for n in ALIASES["alt_ft"] if n in lower), "")
    if alt_col.lower() in ("baro_altitude", "geoaltitude") and "alt_ft" in out:
        out["alt_ft"] = pd.to_numeric(out["alt_ft"], errors="coerce") * M_TO_FT
    spd_col = next((lower[n] for n in ALIASES["speed_kt"] if n in lower), "")
    if spd_col.lower() == "velocity" and "speed_kt" in out:
        out["speed_kt"] = pd.to_numeric(out["speed_kt"], errors="coerce") * MS_TO_KT
    if "alt_ft" in out:
        out["alt_ft"] = out["alt_ft"].replace("ground", 0)
    return normalize(out)


def load_sbs(path: Path) -> pd.DataFrame:
    """SBS/BaseStation (port 30003) text: MSG,<type>,...,<date>,<time>,...,callsign,alt,gs,trk,lat,lon,..."""
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 16 or p[0] != "MSG":
                continue
            try:
                ts = pd.Timestamp(f"{p[6]} {p[7]}", tz="UTC").timestamp()
            except ValueError:
                continue
            rows.append({"time": ts, "icao24": p[4], "callsign": p[10].strip() or None, "alt_ft": p[11] or None,
                         "speed_kt": p[12] or None, "track_deg": p[13] or None,
                         "lat": p[14] or None, "lon": p[15] or None})
    df = pd.DataFrame(rows, columns=COLUMNS)
    # Position and velocity arrive in separate messages; carry the latest values forward.
    df = df.sort_values(["icao24", "time"])
    for c in ["callsign", "alt_ft", "speed_kt", "track_deg"]:
        df[c] = df.groupby("icao24")[c].ffill()
    return normalize(df)


def load_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in (".sbs", ".txt", ".log", ".basestation"):
        return load_sbs(path)
    return load_csv(path)
