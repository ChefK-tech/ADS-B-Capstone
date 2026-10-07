"""Flight analysis: aerotow detection (tow plane + glider pairs and release points)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from reference import is_glider
from sources import _haversine_nm

TOW_NM = 0.3          # glider and tug at most this far apart while on tow
RELEASE_NM = 0.5      # separation that counts as released
MIN_TOW_S = 45        # shorter "formation" than this is a coincidence
MAX_ALT_DIFF_FT = 1100  # OpenSky track altitudes are quantized to ~1000 ft
START_WINDOW_S = 600  # tow must begin within this long of the glider's first fix


def _flights(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {fid: g.sort_values("time") for fid, g in df.groupby("flight_id", sort=False)}


def _glider_flags(df: pd.DataFrame) -> dict[str, bool]:
    cols = [c for c in ("type", "category", "desc") if c in df.columns]
    first = df.drop_duplicates("flight_id").set_index("flight_id")
    return {fid: is_glider(*(str(row.get(c, "")) for c in ("type", "category", "desc")))
            for fid, row in first[cols].iterrows()} if cols else {}


def _tow_phase(g: pd.DataFrame, t: pd.DataFrame):
    """Return (start_idx, release_idx, duration_s) of glider fixes flown in formation with tug t."""
    gt = g["time"].to_numpy()
    tt = t["time"].to_numpy()
    lo, hi = max(gt[0], tt[0]), min(gt[-1], tt[-1])
    if hi - lo < MIN_TOW_S:
        return None
    sel = np.where((gt >= lo) & (gt <= hi))[0]
    if len(sel) < 3:
        return None
    lat = np.interp(gt[sel], tt, t["lat"].to_numpy())
    lon = np.interp(gt[sel], tt, t["lon"].to_numpy())
    dist = _haversine_nm(g["lat"].to_numpy()[sel], g["lon"].to_numpy()[sel], lat, lon)
    galt, talt = g["alt_ft"].to_numpy(dtype=float)[sel], t["alt_ft"].to_numpy(dtype=float)
    talt_i = np.interp(gt[sel], tt, np.nan_to_num(talt, nan=np.nanmean(talt) if np.isfinite(talt).any() else 0))
    alt_ok = ~(np.abs(galt - talt_i) > MAX_ALT_DIFF_FT)  # NaN altitude -> not disqualifying

    together = (dist <= TOW_NM) & alt_ok
    starts = np.where(together & (gt[sel] - gt[0] <= START_WINDOW_S))[0]
    if not len(starts):
        return None
    i0 = starts[0]
    # released at the first of two consecutive fixes beyond RELEASE_NM (one bad fix is tolerated)
    apart = dist > RELEASE_NM
    rel = len(sel) - 1
    for k in range(i0 + 1, len(sel)):
        if apart[k] and (k + 1 >= len(sel) or apart[k + 1]):
            rel = k
            break
    last_together = rel - 1 if rel > i0 else i0
    dur = gt[sel[last_together]] - gt[sel[i0]]
    if dur < MIN_TOW_S or last_together - i0 < 2:
        return None
    return sel[i0], sel[last_together], float(dur)


def detect_tows(df: pd.DataFrame, airport: dict | None = None) -> list[dict]:
    """Pair each glider flight with the powered flight that towed it and find the release.

    Returns dicts: glider, tug (flight_ids), t_start, t_release (unix s), lat, lon, alt_ft,
    agl_ft (if airport given), tow_s.
    """
    if df.empty or "flight_id" not in df.columns:
        return []
    flags = _glider_flags(df)
    flights = _flights(df)
    gliders = [f for f, isg in flags.items() if isg]
    tugs = [f for f, isg in flags.items() if not isg]
    out = []
    for gf in gliders:
        g = flights[gf]
        best = None
        for tf in tugs:
            t = flights[tf]
            if t["time"].iloc[-1] < g["time"].iloc[0] or t["time"].iloc[0] > g["time"].iloc[-1]:
                continue
            ph = _tow_phase(g, t)
            if ph and (best is None or ph[2] > best[1][2]):
                best = (tf, ph)
        if not best:
            continue
        tf, (i0, ir, dur) = best
        rel = g.iloc[ir]
        alt = None if pd.isna(rel["alt_ft"]) else float(rel["alt_ft"])
        out.append({
            "glider": gf, "tug": tf,
            "t_start": float(g["time"].iloc[i0]), "t_release": float(rel["time"]),
            "lat": float(rel["lat"]), "lon": float(rel["lon"]), "alt_ft": alt,
            "agl_ft": None if alt is None or not airport else alt - airport["elev_ft"],
            "tow_s": dur,
        })
    return out
