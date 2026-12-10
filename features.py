"""Flight features: the numbers computed for every flight, and the registry you can add to.

There are two kinds of numbers, and you can add your own of each in my_features.py:

  FIX METRICS      one value per position fix (a new column), e.g. turn rate. They are charted against time.
  FLIGHT FEATURES  one value per flight, e.g. mean turn rate. They fill the feature table, the scatter plot
                   and the histogram in the dashboard.

Everything registered here shows up automatically in `adsb_playback.py analyze` (interactive dashboard)
and `adsb_playback.py plot` (matplotlib). The built-in features reproduce the Capstone_Fall notebook.

Data conventions (the project's normalized schema, see sources.py):
    time (unix s), icao24, callsign, lat, lon, alt_ft, speed_kt, track_deg, flight_id, origin, dest,
    type, reg, desc, category.  "On the ground" fixes have alt_ft == 0.
"""
from __future__ import annotations

import importlib
import math

import numpy as np
import pandas as pd

from sources import _haversine_nm

FIX_METRICS: dict[str, dict] = {}
FLIGHT_FEATURES: dict[str, dict] = {}
CUSTOM_PLOTS: dict[str, dict] = {}

# Thresholds for the "quality_pass" flag (from the notebook). They only mark flights; nothing is deleted.
# Change them from my_features.py, e.g.  features.QUALITY["min_duration_min"] = 3
QUALITY = {"min_observations": 100, "min_duration_min": 10, "min_turn_fraction": 0.8, "max_gap_s": 300}
# Optional: set from my_features.py to keep ONLY these per-flight features in the output table (dashboard,
# CSVs, clustering page). quality_pass is still computed from the full set first, so it is unaffected.
FEATURE_ALLOWLIST: list[str] | None = None
SPLIT_GAP_S = 1800      # a gap longer than this (30 min) starts a new flight segment, as in the notebook
MAX_RATE_DT_S = 30      # rates (turn, climb, accel) are only computed across fixes at most this far apart


class Ctx:
    """Handed to your functions.
    airport   the airport dict (icao, name, lat, lon, elev_ft) or None
    fixes     DataFrame of every fix of every flight (all metric columns)
    table     DataFrame of every flight's features (one row per flight, indexed by flight_id)
    features  the selected flight's features as a dict (only for flight plots)
    options   extra settings given on the command line (e.g. --x / --y for plots)
    """

    def __init__(self, airport=None, fixes=None, table=None, features=None, options=None):
        self.airport, self.fixes, self.table = airport, fixes, table
        self.features, self.options = features, options or {}


# --------------------------------------------------------------------------- #
# Registration decorators (use these in my_features.py)
# --------------------------------------------------------------------------- #
def fix_metric(name: str, label: str | None = None, unit: str = "", chart: bool = True,
               needs_airport: bool = False):
    """Register a per-fix metric. Your function gets (df, ctx) and returns one value per row of df.
    df holds ALL flights' fixes, sorted by flight_id then time, and already contains every metric
    registered before yours (e.g. df["altitude_ft"], df["turn_rate_deg_s"])."""
    def deco(fn):
        FIX_METRICS[name] = {"fn": fn, "label": label or name, "unit": unit, "chart": chart,
                             "needs_airport": needs_airport}
        return fn
    return deco


def flight_feature(name: str, label: str | None = None, unit: str = "", digits: int = 2,
                   needs_airport: bool = False):
    """Register a per-flight feature. Your function gets (g, ctx), where g is ONE flight's fixes (a DataFrame
    sorted by time with all metric columns), and returns a single number."""
    def deco(fn):
        FLIGHT_FEATURES[name] = {"fn": fn, "label": label or name, "unit": unit, "digits": digits,
                                 "needs_airport": needs_airport}
        return fn
    return deco


def custom_plot(name: str, scope: str = "flight", description: str = ""):
    """Register a matplotlib plot for `adsb_playback.py plot --plot NAME`.
    scope="flight": your function gets (g, ctx) -- g is one flight's fixes.
    scope="all":    your function gets (table, ctx) -- table has one row per flight.
    Draw with matplotlib.pyplot (import it inside your function); the runner shows or saves the figure."""
    if scope not in ("flight", "all"):
        raise ValueError("scope must be 'flight' or 'all'")

    def deco(fn):
        CUSTOM_PLOTS[name] = {"fn": fn, "scope": scope, "description": description}
        return fn
    return deco


def rate_per_s(df: pd.DataFrame, values: pd.Series, wrap360: bool = False) -> pd.Series:
    """Change in `values` per second between consecutive fixes of the same flight.
    NaN across gaps longer than MAX_RATE_DT_S. wrap360=True for angles (handles 359 -> 1 degrees)."""
    change = values.groupby(df["flight_id"], sort=False).diff()
    if wrap360:
        change = ((change + 180) % 360) - 180
    dt = df.groupby("flight_id", sort=False)["time"].diff()
    return (change / dt).where(dt.between(0.1, MAX_RATE_DT_S))


# --------------------------------------------------------------------------- #
# Built-in per-fix metrics
# --------------------------------------------------------------------------- #
@fix_metric("on_ground", "On ground", chart=False)
def _on_ground(df, ctx):
    return df["alt_ft"].eq(0)


@fix_metric("dt_s", "Seconds since previous fix", "s", chart=False)
def _dt(df, ctx):
    return df.groupby("flight_id", sort=False)["time"].diff()


@fix_metric("altitude_ft", "Altitude (barometric)", "ft")
def _altitude(df, ctx):
    return df["alt_ft"].where(~df["on_ground"])      # ground fixes -> blank, so they don't fake a climb


@fix_metric("speed_kt", "Ground speed", "kt")
def _speed(df, ctx):
    return df["speed_kt"]


@fix_metric("track_deg", "Track", "deg")
def _track(df, ctx):
    return df["track_deg"]


@fix_metric("vertical_rate_fpm", "Vertical rate", "ft/min")
def _vertical_rate(df, ctx):
    return rate_per_s(df, df["altitude_ft"]) * 60


@fix_metric("turn_rate_deg_s", "Turn rate", "deg/s")
def _turn_rate(df, ctx):
    return rate_per_s(df, df["track_deg"], wrap360=True)


@fix_metric("acceleration_kt_s", "Acceleration", "kt/s")
def _acceleration(df, ctx):
    return rate_per_s(df, df["speed_kt"])


@fix_metric("dist_airport_nm", "Distance from airport", "nm", needs_airport=True)
def _dist_airport(df, ctx):
    return _haversine_nm(ctx.airport["lat"], ctx.airport["lon"], df["lat"].to_numpy(), df["lon"].to_numpy())


@fix_metric("agl_ft", "Height above field", "ft", needs_airport=True)
def _agl(df, ctx):
    return df["altitude_ft"] - ctx.airport["elev_ft"]


# --------------------------------------------------------------------------- #
# Built-in per-flight features
# --------------------------------------------------------------------------- #
def _abs_mean(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.abs().mean()) if len(s) else math.nan


def _abs_max(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.abs().max()) if len(s) else math.nan


def _airborne(g: pd.DataFrame) -> pd.DataFrame:
    return g[~g["on_ground"] & g["altitude_ft"].notna()]


@flight_feature("observations", "Position fixes", digits=0)
def _f_obs(g, ctx):
    return len(g)


@flight_feature("duration_min", "Duration", "min", 1)
def _f_dur(g, ctx):
    return (g["time"].iloc[-1] - g["time"].iloc[0]) / 60


@flight_feature("distance_nm", "Distance flown", "nm", 1)
def _f_dist(g, ctx):
    lat, lon = g["lat"].to_numpy(), g["lon"].to_numpy()
    return float(np.nansum(_haversine_nm(lat[:-1], lon[:-1], lat[1:], lon[1:]))) if len(g) > 1 else 0.0


@flight_feature("airborne_fraction", "Fraction of fixes airborne", "", 2)
def _f_airfrac(g, ctx):
    return float((~g["on_ground"]).mean())


@flight_feature("max_speed_kt", "Max ground speed", "kt", 0)
def _f_vmax(g, ctx):
    return float(g["speed_kt"].max())


@flight_feature("mean_speed_kt", "Mean ground speed", "kt", 0)
def _f_vmean(g, ctx):
    return float(g["speed_kt"].mean())


@flight_feature("max_altitude_ft", "Max altitude", "ft", 0)
def _f_amax(g, ctx):
    return float(g["altitude_ft"].max())


@flight_feature("min_altitude_ft", "Min altitude (airborne)", "ft", 0)
def _f_amin(g, ctx):
    return float(g["altitude_ft"].min())


@flight_feature("mean_abs_turn_rate_deg_s", "Mean |turn rate|", "deg/s", 2)
def _f_turn_mean(g, ctx):
    return _abs_mean(g["turn_rate_deg_s"])


@flight_feature("max_abs_turn_rate_deg_s", "Max |turn rate|", "deg/s", 2)
def _f_turn_max(g, ctx):
    return _abs_max(g["turn_rate_deg_s"])


@flight_feature("mean_abs_acceleration_kt_s", "Mean |acceleration|", "kt/s", 3)
def _f_acc_mean(g, ctx):
    return _abs_mean(g["acceleration_kt_s"])


@flight_feature("max_abs_acceleration_kt_s", "Max |acceleration|", "kt/s", 2)
def _f_acc_max(g, ctx):
    return _abs_max(g["acceleration_kt_s"])


@flight_feature("mean_abs_vertical_rate_fpm", "Mean |vertical rate|", "ft/min", 0)
def _f_vr_mean(g, ctx):
    return _abs_mean(g["vertical_rate_fpm"])


@flight_feature("max_abs_vertical_rate_fpm", "Max |vertical rate|", "ft/min", 0)
def _f_vr_max(g, ctx):
    return _abs_max(g["vertical_rate_fpm"])


@flight_feature("turn_sample_fraction", "Fixes with a valid turn rate", "", 2)
def _f_turnfrac(g, ctx):
    return float(g["turn_rate_deg_s"].notna().mean())


@flight_feature("max_internal_gap_s", "Longest gap between fixes", "s", 0)
def _f_gap(g, ctx):
    dt = g["dt_s"]
    dt = dt[dt <= SPLIT_GAP_S]
    return float(dt.max()) if len(dt) else math.nan


@flight_feature("airborne_observations", "Airborne fixes", "", 0)
def _f_air_n(g, ctx):
    return len(_airborne(g))


@flight_feature("airborne_mean_turn_rate_deg_s", "Airborne mean |turn rate|", "deg/s", 2)
def _f_air_turn(g, ctx):
    return _abs_mean(_airborne(g)["turn_rate_deg_s"])


@flight_feature("airborne_mean_acceleration_kt_s", "Airborne mean |acceleration|", "kt/s", 3)
def _f_air_acc(g, ctx):
    return _abs_mean(_airborne(g)["acceleration_kt_s"])


@flight_feature("airborne_mean_vertical_rate_fpm", "Airborne mean |vertical rate|", "ft/min", 0)
def _f_air_vr(g, ctx):
    return _abs_mean(_airborne(g)["vertical_rate_fpm"])


@flight_feature("airborne_speed_std_kt", "Airborne speed std dev", "kt", 1)
def _f_air_std(g, ctx):
    s = _airborne(g)["speed_kt"].dropna()
    return float(s.std()) if len(s) > 1 else math.nan


@flight_feature("min_dist_airport_nm", "Closest approach to airport", "nm", 2, needs_airport=True)
def _f_mind(g, ctx):
    return float(g["dist_airport_nm"].min())


@flight_feature("max_agl_ft", "Max height above field", "ft", 0, needs_airport=True)
def _f_maxagl(g, ctx):
    return float(g["agl_ft"].max())


# --------------------------------------------------------------------------- #
# Computing everything
# --------------------------------------------------------------------------- #
_custom_loaded = False


def load_custom() -> None:
    """Import my_features.py (once) so its decorators register. A missing file is fine; errors inside it
    are not swallowed, so you see your own mistakes."""
    global _custom_loaded
    if _custom_loaded:
        return
    _custom_loaded = True
    try:
        importlib.import_module("my_features")
    except ModuleNotFoundError as e:
        if e.name != "my_features":
            raise


def split_on_gaps(df: pd.DataFrame, gap_s: float = SPLIT_GAP_S) -> pd.DataFrame:
    """Start a new flight wherever one aircraft's fixes are more than gap_s apart. The extra pieces get
    ids like '<flight_id>#1'. (The notebook split on 30-minute gaps; the new-leg flag in trace files
    is already applied by loaders.py.)"""
    df = df.sort_values(["flight_id", "time"]).copy()
    if not gap_s:
        return df
    gap = df.groupby("flight_id", sort=False)["time"].diff()
    part = (gap > gap_s).groupby(df["flight_id"], sort=False).cumsum().astype(int)
    df["flight_id"] = np.where(part > 0, df["flight_id"] + "#" + part.astype(str), df["flight_id"])
    return df


def _first(g: pd.DataFrame, col: str) -> str:
    return next((x for x in g[col] if isinstance(x, str) and x), "") if col in g else ""


def compute(df: pd.DataFrame, airport: dict | None = None, split_gap_s: float = SPLIT_GAP_S,
            min_fixes: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute every registered metric and feature.
    Returns (fixes, table): fixes has one row per fix with the metric columns added; table has one row per
    flight (indexed by flight_id) with its info, features and a quality_pass flag."""
    load_custom()
    df = split_on_gaps(df, split_gap_s)
    if min_fixes > 1:
        df = df[df["flight_id"].map(df["flight_id"].value_counts()) >= min_fixes]
    if df.empty:
        raise ValueError(f"no flights with at least {min_fixes} position fixes")
    df = df.sort_values(["flight_id", "time"]).reset_index(drop=True)
    ctx = Ctx(airport=airport)

    warned = set()

    def warn(kind, name, e):
        if (kind, name) not in warned:
            warned.add((kind, name))
            print(f"  warning: {kind} {name!r} failed ({type(e).__name__}: {e}); leaving it blank", flush=True)

    for name, m in FIX_METRICS.items():
        if m["needs_airport"] and not airport:
            continue
        try:
            df[name] = m["fn"](df, ctx)
        except Exception as e:  # a mistake in your own metric shouldn't stop the whole analysis
            warn("metric", name, e)
            df[name] = np.nan

    rows = []
    for fid, g in df.groupby("flight_id", sort=False):
        row = {"flight_id": fid, "callsign": _first(g, "callsign"), "icao24": g["icao24"].iloc[0],
               "type": _first(g, "type"), "reg": _first(g, "reg"), "desc": _first(g, "desc"),
               "origin": _first(g, "origin"), "dest": _first(g, "dest"), "start_time": float(g["time"].iloc[0])}
        for name, f in FLIGHT_FEATURES.items():
            if f["needs_airport"] and not airport:
                continue
            try:
                row[name] = f["fn"](g, ctx)
            except Exception as e:
                warn("feature", name, e)
                row[name] = math.nan
        rows.append(row)
    table = pd.DataFrame(rows).set_index("flight_id")

    q = QUALITY
    ok = pd.Series(True, index=table.index)
    for col, op, lim in (("observations", ">=", q["min_observations"]), ("duration_min", ">=", q["min_duration_min"]),
                         ("turn_sample_fraction", ">=", q["min_turn_fraction"]), ("max_internal_gap_s", "<=", q["max_gap_s"])):
        if col in table:
            ok &= (table[col] >= lim) if op == ">=" else (table[col] <= lim)
    table["quality_pass"] = ok
    if FEATURE_ALLOWLIST is not None:
        unknown = [n for n in FEATURE_ALLOWLIST if n not in FLIGHT_FEATURES]
        if unknown:
            print(f"  warning: FEATURE_ALLOWLIST names features that don't exist: {unknown}", flush=True)
        table = table.drop(columns=[n for n in FLIGHT_FEATURES if n in table.columns and n not in FEATURE_ALLOWLIST])
    return df, table


DEFAULT_CLUSTER_FEATURES = ["airborne_mean_turn_rate_deg_s", "airborne_mean_vertical_rate_fpm"]


def cluster_flights(table: pd.DataFrame, cols: list[str] | None = None, eps: float = 0.5,
                    min_samples: int = 5, min_airborne: int = 50) -> pd.Series:
    """DBSCAN on standardized features, as in the notebook. Returns a label per flight (-1 = outlier,
    NaN = not clustered because it lacked data or had fewer than min_airborne airborne fixes).
    Needs scikit-learn (pip install -r requirements-analysis.txt)."""
    try:
        from sklearn.cluster import DBSCAN
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        raise SystemExit("clustering needs scikit-learn:  pip install scikit-learn")
    cols = cols or DEFAULT_CLUSTER_FEATURES
    missing = [c for c in cols if c not in table]
    if missing:
        raise SystemExit(f"unknown feature(s) for clustering: {missing}. Available: {list(table.columns)}")
    ok = table[cols].notna().all(axis=1)
    if "airborne_observations" in table:
        ok &= table["airborne_observations"] >= min_airborne
    labels = pd.Series(np.nan, index=table.index)
    if ok.sum() >= 2:
        X = StandardScaler().fit_transform(table.loc[ok, cols])
        labels[ok] = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    return labels


def find_flight(table: pd.DataFrame, key: str) -> list[str]:
    """Flight ids matching a flight id, an ICAO hex code, or a callsign / callsign prefix."""
    key = key.strip()
    if key in table.index:
        return [key]
    k = key.lower()
    hits = table.index[(table["icao24"].str.lower() == k) | table["callsign"].str.lower().str.startswith(k)]
    return list(hits)
