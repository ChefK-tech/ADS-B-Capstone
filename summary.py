"""Flight summaries and "flights or points" data for the clustering page.

Two ways to look at the same data:

    flights   ONE row per flight (a summary: every feature plus the aircraft type). 36 flights = 36 dots.
    points    EVERY position fix is its own row (its own speed, turn rate, deviation, ...). A flight is many dots.

This module
  * writes the flights summary CSV                       (write_summary_csv)
  * collapses a "combined"/fixes CSV into that summary   (flights_from_points)
  * reads either kind of CSV and says which it is        (read_csv)
  * picks the numeric columns to cluster on              (default_features)
  * thins a huge points table to a size the models can fit (sample_points)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

import features as F

# Columns that describe a flight or a fix but are never used as a clustering feature.
NON_FEATURES = {"flight_id", "time", "time_utc", "icao24", "callsign", "type", "reg", "desc", "category",
                "origin", "dest", "start_time", "quality_pass", "aircraft_class", "cluster", "lat", "lon",
                "observations", "static_heading_deg"}
# The identifying columns written first in the summary CSV (when present).
INFO_COLUMNS = ["flight_id", "callsign", "icao24", "reg", "type", "aircraft_class", "origin", "dest",
                "start_time", "quality_pass"]


def _label_fn():
    """aircraft_class() from my_features.py if you have one, else the ICAO type code."""
    try:
        import my_features
        fn = getattr(my_features, "aircraft_class", None)
    except ImportError:
        fn = None
    return fn or (lambda row: row.get("type") or "unknown")


def feature_meta(name: str) -> dict:
    """label / unit / digits for a column, from the feature registries; sensible defaults for anything else."""
    F.load_custom()
    if name in F.FLIGHT_FEATURES:
        m = F.FLIGHT_FEATURES[name]
        return {"label": m["label"], "unit": m["unit"], "digits": m["digits"]}
    if name in F.FIX_METRICS:
        m = F.FIX_METRICS[name]
        return {"label": m["label"], "unit": m["unit"], "digits": 2}
    return {"label": name.replace("_", " "), "unit": "", "digits": 2}


# --------------------------------------------------------------------------- #
# Flights summary (one row per flight)
# --------------------------------------------------------------------------- #
def flights_from_table(table: pd.DataFrame, label_fn=None) -> pd.DataFrame:
    """The per-flight feature table from features.compute(), with the aircraft class added and the
    identifying columns first. One row per flight."""
    label_fn = label_fn or _label_fn()
    t = table.copy()
    t.index.name = "flight_id"
    t = t.reset_index()
    t["aircraft_class"] = [str(label_fn(r)) for _, r in t.iterrows()]
    first = [c for c in INFO_COLUMNS if c in t.columns]
    rest = [c for c in t.columns if c not in first and c not in ("desc", "category")]
    return t[first + rest]


def split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(per_flight, per_fix) numeric columns of a table with a flight_id column.
    A column is per-flight if it never changes within any one flight (e.g. 'max_altitude_ft' repeated on every
    row of a combined CSV); per-fix if it changes within at least one flight (e.g. speed)."""
    num = [c for c in df.select_dtypes("number").columns if c not in NON_FEATURES]
    varies = df.groupby("flight_id", sort=False)[num].nunique(dropna=True).max()
    per_fix = [c for c in num if varies[c] > 1]
    per_flight = [c for c in num if varies[c] <= 1]
    return per_flight, per_fix


def flights_from_points(df: pd.DataFrame, label_fn=None) -> pd.DataFrame:
    """Collapse a points table (every fix on its own row, flight features repeated) to one row per flight.
    Per-flight columns are taken from the flight's first row. Per-fix columns are dropped from the summary."""
    if "flight_id" not in df.columns:
        raise SystemExit("this CSV has no flight_id column, so it can't be summarised per flight")
    per_flight, _ = split_columns(df)
    info = [c for c in ("callsign", "icao24", "reg", "type", "origin", "dest", "start_time", "quality_pass")
            if c in df.columns]
    g = df.groupby("flight_id", sort=False)
    out = g[info + per_flight].first().reset_index()
    out["observations"] = g.size().to_numpy() if "observations" not in out.columns else out["observations"]
    label_fn = label_fn or _label_fn()
    out["aircraft_class"] = [str(label_fn(r)) for _, r in out.iterrows()]
    first = [c for c in INFO_COLUMNS if c in out.columns]
    return out[first + [c for c in out.columns if c not in first]]


def write_summary_csv(flights: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flights.to_csv(path, index=False)
    n_feat = len(default_features(flights, "flights"))
    print(f"wrote {path} (one row per flight: {len(flights)} flights, {n_feat} features + aircraft type)")


# --------------------------------------------------------------------------- #
# Reading either kind of CSV
# --------------------------------------------------------------------------- #
def read_csv(path: str | Path) -> tuple[str, pd.DataFrame]:
    """Read a CSV and say what it is: ("flights", df) if every flight_id appears once (a summary), or
    ("points", df) if flights repeat (a combined / fixes CSV). Without a flight_id column every row is
    treated as one flight."""
    df = pd.read_csv(path, low_memory=False)
    if "flight_id" not in df.columns:
        df.insert(0, "flight_id", [f"row{i}" for i in range(len(df))])
        return "flights", df
    kind = "points" if df["flight_id"].duplicated().any() else "flights"
    return kind, df


def default_features(df: pd.DataFrame, kind: str) -> list[str]:
    """Numeric columns to cluster on. flights: every numeric column of the summary. points: the per-fix
    columns (flight-level numbers repeated on every row would just weight long flights more)."""
    if kind == "flights":
        return [c for c in df.select_dtypes("number").columns if c not in NON_FEATURES]
    F.load_custom()
    hidden = {n for n, m in F.FIX_METRICS.items() if not m["chart"]}          # on_ground, dt_s
    _, per_fix = split_columns(df)
    return [c for c in per_fix if c not in hidden]


def sample_points(df: pd.DataFrame, max_points: int, seed: int = 0) -> pd.DataFrame:
    """Thin a points table to about max_points rows. Every flight keeps its share (at least one fix), so no
    aircraft type vanishes. Models like SVM and Gradient Boosting get slow on tens of thousands of rows."""
    if not max_points or len(df) <= max_points:
        return df.reset_index(drop=True)
    frac = max_points / len(df)
    parts = []
    for i, (_, g) in enumerate(df.groupby("flight_id", sort=False)):
        k = max(1, int(round(len(g) * frac)))
        parts.append(g.sample(n=min(k, len(g)), random_state=seed + i).sort_index())
    return pd.concat(parts).reset_index(drop=True)


def describe(kind: str, df: pd.DataFrame) -> str:
    if kind == "flights":
        return f"{len(df)} flights (one point per flight)"
    return f"{len(df):,} points from {df['flight_id'].nunique()} flights (every position fix is a point)"
