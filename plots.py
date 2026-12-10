"""Matplotlib plots, run with `adsb_playback.py plot`. Built-ins live here; add your own in my_features.py
with @custom_plot (see features.custom_plot). matplotlib is imported inside the functions so the rest of
the tool works without it (pip install -r requirements-analysis.txt)."""
from __future__ import annotations

import features as F
from features import custom_plot


def _minutes(g):
    return (g["time"] - g["time"].iloc[0]) / 60


@custom_plot("overview", "flight", "Altitude, speed, turn rate, vertical rate, track and the feature list for one flight")
def overview(g, ctx):
    import math

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    t = _minutes(g)
    panels = [("altitude_ft", ax[0][0]), ("speed_kt", ax[0][1]), ("turn_rate_deg_s", ax[1][0]), ("vertical_rate_fpm", ax[1][1])]
    for name, a in panels:
        if name in g:
            m = F.FIX_METRICS[name]
            a.plot(t, g[name], lw=1.2)
            a.set_xlabel("Minutes since first fix")
            a.set_ylabel(f"{m['label']} ({m['unit']})" if m["unit"] else m["label"])
            a.grid(alpha=0.3)
    track = ax[0][2]
    sc = track.scatter(g["lon"], g["lat"], c=g["altitude_ft"], s=8, cmap="viridis")
    track.set_title("Track (colour = altitude, ft)")
    track.set_xlabel("Longitude")
    track.set_ylabel("Latitude")
    track.set_aspect(1 / max(0.2, math.cos(math.radians(g["lat"].mean()))))   # roughly equal distance scales
    fig.colorbar(sc, ax=track)
    text = ax[1][2]
    text.axis("off")
    feats = ctx.features or {}
    lines = []
    for name, f in F.FLIGHT_FEATURES.items():
        if name in feats:
            v = feats[name]
            lines.append(f"{f['label'][:34]:<34} {'-' if v != v else format(v, f',.{f['digits']}f')} {f['unit']}")
    text.text(0, 1, "\n".join(lines[:34]), va="top", family="monospace", fontsize=7)
    who = g["callsign"].iloc[0] or g["icao24"].iloc[0]
    fig.suptitle(f"Flight {who}  ({g['flight_id'].iloc[0]})")
    fig.tight_layout()


@custom_plot("scatter", "all", "Scatter of two features for all flights (--x and --y), coloured by cluster if available")
def scatter(table, ctx):
    import matplotlib.pyplot as plt

    x = ctx.options.get("x") or "airborne_mean_turn_rate_deg_s"
    y = ctx.options.get("y") or "airborne_mean_vertical_rate_fpm"
    for c in (x, y):
        if c not in table:
            raise SystemExit(f"unknown feature {c!r}. Available: {[c for c in table.columns if table[c].dtype.kind in 'fi']}")
    d = table.dropna(subset=[x, y])
    fig, a = plt.subplots(figsize=(9, 6.5))
    if "cluster" in d and d["cluster"].notna().any():
        for lab, grp in d.groupby("cluster"):
            a.scatter(grp[x], grp[y], s=22, alpha=0.8, label="outlier" if lab == -1 else f"cluster {int(lab)}")
        a.legend()
    else:
        a.scatter(d[x], d[y], s=22, alpha=0.8, c=["tab:blue" if q else "tab:gray" for q in d["quality_pass"]])
    sel = ctx.options.get("highlight")
    if sel is not None and sel in d.index:
        a.scatter([d.loc[sel, x]], [d.loc[sel, y]], s=160, facecolors="none", edgecolors="orange", linewidths=2.5)
    a.set_xlabel(F.FLIGHT_FEATURES[x]["label"] if x in F.FLIGHT_FEATURES else x)
    a.set_ylabel(F.FLIGHT_FEATURES[y]["label"] if y in F.FLIGHT_FEATURES else y)
    a.set_title(f"{len(d)} flights")
    a.grid(alpha=0.3)


@custom_plot("distributions", "all", "Histograms of the main features across all flights")
def distributions(table, ctx):
    import matplotlib.pyplot as plt

    names = [n for n in ("duration_min", "distance_nm", "max_speed_kt", "max_altitude_ft", "mean_abs_turn_rate_deg_s",
                         "mean_abs_vertical_rate_fpm") if n in table]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for a, n in zip(axes.ravel(), names):
        a.hist(table[n].dropna(), bins=20, color="tab:blue", alpha=0.8)
        f = F.FLIGHT_FEATURES[n]
        a.set_xlabel(f"{f['label']} ({f['unit']})" if f["unit"] else f["label"])
        a.set_ylabel("Flights")
    fig.suptitle(f"{len(table)} flights")
    fig.tight_layout()
