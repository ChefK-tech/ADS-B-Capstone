"""Build the interactive analysis dashboard: one self-contained HTML file (works offline, no libraries)."""
from __future__ import annotations

import html as _html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import features as F

TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def _num(v, nd: int = 3):
    """JSON-safe number: NaN/inf/None/garbage -> None."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def build_payload(fixes: pd.DataFrame, table: pd.DataFrame, airport: dict | None = None,
                  max_points: int = 1500) -> dict:
    have_ap = airport is not None
    metrics = [{"name": n, "label": m["label"], "unit": m["unit"]} for n, m in F.FIX_METRICS.items()
               if m["chart"] and (have_ap or not m["needs_airport"]) and n in fixes.columns]
    feats = [{"name": n, "label": f["label"], "unit": f["unit"], "digits": f["digits"]}
             for n, f in F.FLIGHT_FEATURES.items() if (have_ap or not f["needs_airport"]) and n in table.columns]
    has_clusters = "cluster" in table.columns and table["cluster"].notna().any()
    groups = {fid: g for fid, g in fixes.groupby("flight_id", sort=False)}

    flights = []
    for fid, row in table.sort_values("start_time").iterrows():
        g = groups[fid]
        n = len(g)
        # Keep at most max_points fixes per flight (always including the last one) so the file stays small.
        idx = np.unique(np.r_[np.arange(0, n, max(1, math.ceil(n / max_points))), n - 1])
        gs = g.iloc[idx]
        t0 = g["time"].iloc[0]
        cl = row["cluster"] if has_clusters else None
        flights.append({
            "id": str(fid), "cs": row["callsign"], "icao": row["icao24"], "type": row["type"], "reg": row["reg"],
            "desc": row["desc"], "o": row["origin"], "d": row["dest"], "start": _num(row["start_time"], 1),
            "q": bool(row["quality_pass"]),
            "cl": None if cl is None or pd.isna(cl) else int(cl),
            "f": {f["name"]: _num(row[f["name"]]) for f in feats},
            "t": [_num(x) for x in (gs["time"] - t0) / 60],
            "m": {m["name"]: [_num(x, 2) for x in gs[m["name"]]] for m in metrics},
            "lat": [_num(x, 5) for x in gs["lat"]], "lon": [_num(x, 5) for x in gs["lon"]],
        })
    ap = {k: airport[k] for k in ("icao", "name", "elev_ft")} if airport else None
    return {"flights": flights, "features": feats, "metrics": metrics, "hasClusters": bool(has_clusters),
            "airport": ap, "nfixes": int(len(fixes)), "quality": F.QUALITY}


def build_dashboard(fixes: pd.DataFrame, table: pd.DataFrame, out: Path, title: str = "Flight analysis",
                    airport: dict | None = None, max_points: int = 1500) -> Path:
    payload = build_payload(fixes, table, airport, max_points)
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    page = (TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", data)
            .replace("__TITLE__", _html.escape(title)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
