"""Reference data: aircraft registry (type/registration), runways and airspace.

Everything downloaded is cached under data/ so repeat runs work offline.
"""
from __future__ import annotations

import math
import sys
import time as _time
from pathlib import Path

import pandas as pd
import requests

from sources import session

CACHE = Path(__file__).with_name("data")
AIRCRAFT_DB_URL = "https://github.com/wiedehopf/tar1090-db/raw/csv/aircraft.csv.gz"
RUNWAYS_URL = "https://davidmegginson.github.io/ourairports-data/runways.csv"
AIRSPACE_URL = ("https://services6.arcgis.com/ssFJjBXIUyZDrSYZ/arcgis/rest/services/"
                "Class_Airspace/FeatureServer/0/query")

# ICAO type designators for gliders/motorgliders likely to be seen on ADS-B, plus the generic codes.
GLIDER_TYPES = {
    "GLID", "GLIM", "GLIS", "DG1T", "DG10", "DG80", "DG30", "DG40", "DG50", "DG60", "DG1000",
    "AS21", "AS22", "AS25", "AS26", "AS28", "AS29", "AS31", "AS32", "AS33", "ASK21", "ASK23", "AS14",
    "ARCP", "VENT", "DISC", "DUOD", "LS4", "LS6", "LS8", "LS10", "NIMB", "JANU", "SZD5", "SZD9",
    "PW5", "PW6", "G102", "G103", "G109", "S6", "S10", "SG38", "L13", "L23", "L33", "ARCU", "TG16",
}


def _cached(name: str, url: str, max_age_days: float) -> Path:
    path = CACHE / name
    if not path.exists() or _time.time() - path.stat().st_mtime > max_age_days * 86400:
        print(f"  downloading {name}...", file=sys.stderr)
        r = session.get(url, timeout=180)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    return path


# --------------------------------------------------------------------------- #
# Aircraft type / registration
# --------------------------------------------------------------------------- #
def aircraft_info(icaos) -> pd.DataFrame:
    """Registry rows (icao24 -> reg, type, desc) from the tar1090 aircraft database."""
    path = _cached("aircraft.csv.gz", AIRCRAFT_DB_URL, 30)
    db = pd.read_csv(path, sep=";", header=None, dtype=str, keep_default_na=False,
                     usecols=[0, 1, 2, 4], names=["icao24", "reg", "type", "desc"])
    db["icao24"] = db["icao24"].str.lower()
    want = {str(i).lower() for i in icaos}
    return db[db["icao24"].isin(want)].drop_duplicates("icao24").set_index("icao24")


def enrich_aircraft(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing type/reg/desc columns from the registry. Values already in the data win."""
    if df.empty:
        return df
    try:
        info = aircraft_info(df["icao24"].unique())
    except (requests.RequestException, OSError) as e:
        print(f"  aircraft database unavailable ({e}); skipping type lookup", file=sys.stderr)
        return df
    df = df.copy()
    for col in ("type", "reg", "desc"):
        looked_up = df["icao24"].map(info[col]).fillna("")
        cur = df[col].fillna("").astype(str) if col in df else pd.Series("", index=df.index)
        df[col] = cur.where(cur != "", looked_up)
    return df


def is_glider(type_code: str = "", category: str = "", desc: str = "") -> bool:
    return (str(type_code).upper() in GLIDER_TYPES or str(category).upper() == "B1"
            or "glider" in str(desc).lower())


# --------------------------------------------------------------------------- #
# Map overlays
# --------------------------------------------------------------------------- #
def runways(airport_code: str) -> list[dict]:
    try:
        path = _cached("runways.csv", RUNWAYS_URL, 90)
    except requests.RequestException as e:
        print(f"  runway data unavailable ({e})", file=sys.stderr)
        return []
    rw = pd.read_csv(path, dtype=str, keep_default_na=False)
    rw = rw[(rw["airport_ident"] == airport_code) & (rw["closed"] != "1")]
    out = []
    for r in rw.itertuples(index=False):
        try:
            ends = [[round(float(r.le_latitude_deg), 6), round(float(r.le_longitude_deg), 6)],
                    [round(float(r.he_latitude_deg), 6), round(float(r.he_longitude_deg), 6)]]
        except ValueError:  # runway without surveyed ends
            continue
        out.append({"name": f"{r.le_ident}/{r.he_ident}", "ends": ends,
                    "length_ft": int(float(r.length_ft or 0)), "surface": r.surface})
    return out


def airspace(lat: float, lon: float, radius_nm: float = 30) -> dict | None:
    """FAA Class B/C/D/E airspace polygons around a point as GeoJSON (US only)."""
    dlat = radius_nm / 60
    dlon = dlat / max(0.01, abs(math.cos(math.radians(lat))))
    params = {"where": "1=1", "geometry": f"{lon - dlon},{lat - dlat},{lon + dlon},{lat + dlat}",
              "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,
              "spatialRel": "esriSpatialRelIntersects",
              "outFields": "NAME,CLASS,LOCAL_TYPE,UPPER_VAL,UPPER_UOM,LOWER_VAL,LOWER_UOM",
              "geometryPrecision": 4, "maxAllowableOffset": 0.0005, "f": "geojson"}
    try:
        r = session.get(AIRSPACE_URL, params=params, timeout=60)
        r.raise_for_status()
        gj = r.json()
    except (requests.RequestException, ValueError) as e:
        print(f"  airspace data unavailable ({e})", file=sys.stderr)
        return None
    feats = gj.get("features") or []
    # Class E5 (700 ft floors) covers huge areas and drowns everything else; keep B/C/D/E2-4 surface areas.
    feats = [f for f in feats if f["properties"].get("CLASS") in ("B", "C", "D")
             or f["properties"].get("LOCAL_TYPE") in ("CLASS_E2", "CLASS_E3", "CLASS_E4")]
    return {"type": "FeatureCollection", "features": feats} if feats else None


def overlays(airport: dict | None, rings_nm=(5, 10, 20), with_airspace: bool = True) -> dict | None:
    if not airport:
        return None
    return {
        "runways": runways(airport["icao"]),
        "rings": list(rings_nm),
        "airspace": airspace(airport["lat"], airport["lon"]) if with_airspace else None,
    }
