#!/usr/bin/env python3
"""ADS-B track playback: fetch real data and render it as an animated, self-contained HTML map.

Examples
  python adsb_playback.py demo
  python adsb_playback.py fetch airport KAFF --hours 6 --open
  python adsb_playback.py fetch airport KAFF --live --minutes 30 --open
  python adsb_playback.py fetch opensky --bbox 33.5,-118.8,34.5,-117.5 -o data/lax.csv
  python adsb_playback.py fetch record --lat 33.94 --lon -118.40 --radius 40 --minutes 10 -o data/lax_live.csv
  python adsb_playback.py render data/lax.csv -o lax.html --open
  python adsb_playback.py view ~/Downloads/some_export.csv --airport KAFF
  python adsb_playback.py find-airport "colorado springs"
  python adsb_playback.py analyze data/globe/2026-10-08/KCOS --airport KCOS --open     # per-flight features dashboard
  python adsb_playback.py explore data/globe/2026-10-08/KCOS --airport KCOS --open   # flights map + clustering page
  python adsb_playback.py summarize combined.csv -o flights_summary.csv                 # one row per flight
  python adsb_playback.py cluster flights_summary.csv -o clusters.html                  # cluster the flight summaries
  python adsb_playback.py cluster combined.csv --on points -o clusters_points.html      # cluster every position fix
  python adsb_playback.py plot data/globe/2026-10-08/KCOS --airport KCOS --plot overview --flight UAL1234
"""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

import pandas as pd

import loaders
import reference
import sources
from render import render_html

HERE = Path(__file__).parent


def _parse_time(s: str | None):
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        ts = pd.Timestamp(s)
        return (ts.tz_localize("UTC") if ts.tzinfo is None else ts).timestamp()


def _summary(df: pd.DataFrame) -> str:
    if df.empty:
        return "no data"
    span = (df["time"].max() - df["time"].min()) / 60
    return f"{df['icao24'].nunique()} aircraft, {len(df)} positions, {span:.1f} min"


def _render(df: pd.DataFrame, out: Path, title: str, open_: bool, airport: dict | None = None,
            enrich: bool = True, overlays: bool = True):
    path = render_html(df, out, title, airport, enrich=enrich, with_overlays=overlays)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
    if open_:
        webbrowser.open(path.resolve().as_uri())
    return path


def cmd_fetch(a):
    out = Path(a.output)
    if a.source == "opensky":
        bbox = tuple(float(x) for x in a.bbox.split(","))
        df = sources.fetch_opensky(bbox, max_aircraft=a.max_aircraft)
    else:
        df = sources.record_live(a.lat, a.lon, a.radius, a.minutes, a.interval,
                                    out.with_name(out.stem + "_raw.csv"))
    df = reference.enrich_aircraft(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {out}: {_summary(df)}")
    if a.render:
        _render(df, out.with_suffix(".html"), out.stem, a.open)


def cmd_airport(a):
    ap = sources.lookup_airport(a.code)
    print(f"{ap['icao']} {ap['name']} ({ap['lat']:.4f}, {ap['lon']:.4f}, elev {ap['elev_ft']:.0f} ft)")
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M")
    out = Path(a.output) if a.output else HERE / "data" / f"{ap['icao']}_{stamp}.csv"
    if a.live:
        print(f"Recording live traffic within {a.radius:g} nm for {a.minutes:g} min (adsb.fi, adsb.lol fallback)...")
        raw = sources.record_live(ap["lat"], ap["lon"], a.radius, a.minutes, a.interval,
                                     out.with_name(out.stem + "_raw.csv"))
        df = sources.airport_flights(raw, ap)
    else:
        print(f"Looking up {ap['icao']} departures/arrivals in the last {a.hours:g} h (OpenSky)...")
        df = sources.fetch_airport_opensky(ap, a.hours, a.max_flights)
    if df.empty:
        sys.exit(f"no flights to or from {ap['icao']} found; try a longer --hours or --live")
    df = reference.enrich_aircraft(df)
    if a.only in ("departures", "arrivals"):
        col = "origin" if a.only == "departures" else "dest"
        df = df[df[col] == ap["icao"]]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    flights = df.drop_duplicates("flight_id")
    print(f"saved {out}: {flights.shape[0]} flights "
          f"({(flights.origin == ap['icao']).sum()} from {ap['icao']}, {(flights.dest == ap['icao']).sum()} to {ap['icao']}), "
          f"{len(df)} positions")
    _render(df, out.with_suffix(".html"), f"{ap['icao']} traffic", a.open, ap)


def _load_filtered(a) -> pd.DataFrame:
    """Load every input (files, folders, archives), normalize, and apply --icao/--callsign/--start/--end."""
    print("Loading data...", flush=True)
    df = pd.concat([loaders.load_path(f) for f in a.inputs], ignore_index=True)
    df = sources.normalize(df)
    if a.icao:
        df = df[df["icao24"].isin({x.strip().lower() for x in a.icao.split(",")})]
    if a.callsign:
        pats = [x.strip().upper() for x in a.callsign.split(",")]
        df = df[df["callsign"].str.upper().apply(lambda c: any(c.startswith(p) for p in pats))]
    if (st := _parse_time(a.start)) is not None:
        df = df[df["time"] >= st]
    if (en := _parse_time(a.end)) is not None:
        df = df[df["time"] <= en]
    if df.empty:
        sys.exit("nothing left to render after filtering")
    print(f"loaded {_summary(df)}")
    return df


def cmd_render(a):
    df = _load_filtered(a)
    first = Path(a.inputs[0])
    out = Path(a.output) if a.output else (first.parent / f"{first.name}.html" if first.is_dir()
                                           else first.with_suffix(".html"))
    ap = sources.lookup_airport(a.airport) if a.airport else None
    _render(df, out, a.title or out.stem, a.open, ap, enrich=not a.no_enrich, overlays=not a.no_overlays)


def _analyze_data(a):
    """Shared by `analyze` and `plot`: load, compute every feature, optionally cluster."""
    import features

    df = _load_filtered(a)
    ap = sources.lookup_airport(a.airport) if a.airport else None
    fixes, table = features.compute(df, ap, a.split_gap * 60, a.min_fixes)
    if getattr(a, "cluster", False):
        cols = a.cluster_features.split(",") if a.cluster_features else None
        table["cluster"] = features.cluster_flights(table, cols, a.eps, a.min_samples)
        n = table["cluster"].dropna()
        print(f"clustering: {(n >= 0).sum()} flights in {n[n >= 0].nunique()} cluster(s), {(n == -1).sum()} outliers")
    print(f"analyzed {len(table)} flights ({int(table['quality_pass'].sum())} pass the quality check)")
    return fixes, table, ap


def cmd_analyze(a):
    import dashboard

    fixes, table, ap = _analyze_data(a)
    first = Path(a.inputs[0])
    out = Path(a.output) if a.output else (first.parent / f"{first.name}_analysis.html" if first.is_dir()
                                           else first.with_name(first.stem + "_analysis.html"))
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(a.csv)
        print(f"wrote {a.csv} (one row per flight, {table.shape[1]} columns)")
    if a.fixes_csv:
        _write_fixes_csv(fixes, a.fixes_csv)
    if a.combined_csv:
        _write_combined_csv(fixes, table, a.combined_csv, a.point_metrics)
    if a.summary_csv:
        _write_summary(table, a.summary_csv)
    path = dashboard.build_dashboard(fixes, table, out, a.title or out.stem, ap, a.max_points)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
    if a.open:
        webbrowser.open(path.resolve().as_uri())


HEADING_COLUMNS = ["dynamic_heading_deg", "dynamic_diff_deg", "static_heading_deg", "static_diff_deg",
                   "deviation_weight", "deviation_1_deg", "deviation_2_deg"]
ADSB_COLUMNS = ["flight_id", "time", "time_utc", "icao24", "callsign", "type", "reg", "lat", "lon",
                "alt_ft", "speed_kt", "track_deg"]


def _write_combined_csv(fixes: pd.DataFrame, table: pd.DataFrame, path: str, point_metrics: bool = False) -> None:
    """One CSV: every ADS-B position fix, with the features of its flight repeated on each row.
    Columns: the raw ADS-B data, the per-fix heading and deviation columns (HEADING_COLUMNS), then the
    per-flight features. With point_metrics, every other per-fix metric (vertical rate, turn rate, ...) too."""
    import features

    d = fixes.copy()
    d["time_utc"] = pd.to_datetime(d["time"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
    raw = [c for c in ADSB_COLUMNS if c in d.columns]
    pm = [c for c in (list(features.FIX_METRICS) if point_metrics else HEADING_COLUMNS) if c in d.columns]
    feat = table.drop(columns=[c for c in table.columns if c in raw or c in ("desc", "category")], errors="ignore")
    feat.index.name = "flight_id"
    out = d[raw + pm].merge(feat, left_on="flight_id", right_index=True, how="inner")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.sort_values(["flight_id", "time"]).to_csv(path, index=False)
    print(f"wrote {path} ({len(out):,} rows = ADS-B fixes of {len(feat)} flights, {out.shape[1]} columns)")


def _write_fixes_csv(fixes: pd.DataFrame, path: str) -> None:
    """The per-point dataset: every fix with all metric columns (dynamic/static heading, differences, ...)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fixes.to_csv(path, index=False)
    print(f"wrote {path} (one row per position fix, {fixes.shape[1]} columns)")


def _write_summary(table: pd.DataFrame, path: str, label_fn=None) -> pd.DataFrame:
    """One CSV with ONE ROW PER FLIGHT: identifying columns, aircraft type and class, quality flag, every feature."""
    import summary as S

    flights = S.flights_from_table(table, label_fn)
    S.write_summary_csv(flights, path)
    return flights


def cmd_summarize(a):
    """Turn a combined / fixes CSV (many rows per flight) into the one-row-per-flight summary CSV."""
    import summary as S

    kind, df = S.read_csv(a.csv)
    if kind == "flights":
        sys.exit(f"{a.csv} already has one row per flight ({len(df)} flights); nothing to summarise.")
    out = Path(a.output) if a.output else Path(a.csv).with_name(Path(a.csv).stem + "_summary.csv")
    S.write_summary_csv(S.flights_from_points(df), out)


def cmd_cluster(a):
    """Build the clustering page straight from a CSV: a per-flight summary, or a table of every position fix."""
    import clusters
    import summary as S

    clusters.require_sklearn()
    kind, df = S.read_csv(a.csv)
    on = a.on
    if on == "points" and kind == "flights":
        sys.exit(f"{a.csv} has one row per flight, so there are no individual points to cluster. "
                 "Use a combined/fixes CSV for --on points.")
    flights = S.flights_from_points(df) if kind == "points" else df
    if on == "points":
        df = df.copy()
        df["aircraft_class"] = df["flight_id"].map(flights.set_index("flight_id")["aircraft_class"])
        table = df
    else:
        table = flights
    print(f"clustering on {S.describe(on, table)}")
    only = [c.strip() for c in a.features.split(",")] if a.features else None
    models = _parse_models(a.models, clusters)
    out = Path(a.output) if a.output else Path(a.csv).with_name(Path(a.csv).stem + f"_{on}_clusters.html")
    print("Fitting " + ", ".join(models) + " for every pair of features (this can take a few minutes)...")
    path = clusters.build_page(table, out, a.title or out.stem, kind=on, k=a.clusters, models=models, eps=a.eps,
                               min_samples=a.min_samples, outlier_fraction=a.outlier_fraction, only=only,
                               max_points=a.max_cluster_points)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
    if a.open:
        webbrowser.open(path.resolve().as_uri())


def _parse_models(text: str, clusters) -> tuple:
    models = tuple(m.strip() for m in text.split(",") if m.strip())
    bad = [m for m in models if m not in clusters.ALL_MODELS]
    if bad:
        sys.exit(f"unknown model(s) {bad}; choose from {', '.join(clusters.ALL_MODELS)}")
    return models


def cmd_explore(a):
    """Two linked pages: the geographic flight of each aircraft, and the GMM/QDA clustering models."""
    import clusters
    import features

    clusters.require_sklearn()                         # before any slow work
    df = _load_filtered(a)
    ap = sources.lookup_airport(a.airport) if a.airport else None
    if not a.no_enrich:
        df = reference.enrich_aircraft(df)            # fills aircraft type (the QDA labels) when the data lacks it
    fixes, table = features.compute(df, ap, a.split_gap * 60, a.min_fixes)
    print(f"analyzed {len(table)} flights")
    try:
        import my_features
        label_fn = getattr(my_features, "aircraft_class", None)
    except ImportError:
        label_fn = None

    first = Path(a.inputs[0])
    out = Path(a.output) if a.output else first.parent / (first.name if first.is_dir() else first.stem + "_explore")
    if not a.output and first.is_dir():
        out = first.parent / f"{first.name}_explore"
    out.mkdir(parents=True, exist_ok=True)
    title = a.title or out.name

    map_path = _render(fixes, out / "map.html", title + " - flights", False, ap, enrich=not a.no_enrich)
    link = ('<a href="clusters.html" style="position:fixed;top:8px;left:50%;transform:translateX(-50%);z-index:99999;'
            'padding:6px 12px;background:#1f2937;color:#fff;border-radius:6px;font:13px system-ui,sans-serif;'
            'text-decoration:none;box-shadow:0 1px 4px rgba(0,0,0,.4)">Clustering models \u2192</a>')
    html = map_path.read_text(encoding="utf-8")
    map_path.write_text(html.replace("</body>", link + "</body>", 1) if "</body>" in html else html + link,
                        encoding="utf-8")

    import summary as S

    models = _parse_models(a.models, clusters)
    flights = S.flights_from_table(table, label_fn)                 # one row per flight, with the aircraft class
    if a.summary_csv:
        S.write_summary_csv(flights, a.summary_csv)
    if a.cluster_on == "points":
        pts = fixes.copy()
        by_flight = flights.set_index("flight_id")
        pts["aircraft_class"] = pts["flight_id"].map(by_flight["aircraft_class"])
        for col in ("callsign", "icao24", "type"):
            pts[col] = pts["flight_id"].map(by_flight[col])
        cluster_table = pts
    else:
        cluster_table = flights
    print(f"Clustering on {S.describe(a.cluster_on, cluster_table)}.")
    print("Fitting " + ", ".join(models) + " for every pair of features (this can take a few minutes)...")
    cpath = clusters.build_page(cluster_table, out / "clusters.html", title + " - clustering", map_link="map.html",
                                kind=a.cluster_on, k=a.clusters, models=models, eps=a.eps,
                                min_samples=a.min_samples, outlier_fraction=a.outlier_fraction,
                                max_points=a.max_cluster_points)
    print(f"wrote {cpath} ({cpath.stat().st_size / 1024:.0f} KB)")
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(a.csv)
        print(f"wrote {a.csv} (one row per flight, {table.shape[1]} columns)")
    if a.fixes_csv:
        _write_fixes_csv(fixes, a.fixes_csv)
    if a.combined_csv:
        _write_combined_csv(fixes, table, a.combined_csv, a.point_metrics)
    if a.open:
        webbrowser.open(map_path.resolve().as_uri())


def cmd_plot(a):
    import features

    features.load_custom()
    if a.save:
        import matplotlib
        matplotlib.use("Agg")           # draw to a file, no window needed
    import plots  # noqa: F401  (registers the built-in plots)

    if a.list or not a.inputs:
        print("Plots (add yours in my_features.py with @custom_plot):")
        for n, p in features.CUSTOM_PLOTS.items():
            print(f"  {n:<22} [{p['scope']}] {p['description']}")
        print("\nPer-fix metrics: " + ", ".join(features.FIX_METRICS))
        print("Per-flight features: " + ", ".join(features.FLIGHT_FEATURES))
        return
    if a.plot not in features.CUSTOM_PLOTS:
        sys.exit(f"unknown plot {a.plot!r}; choose from: {', '.join(features.CUSTOM_PLOTS)}")
    spec = features.CUSTOM_PLOTS[a.plot]
    import matplotlib.pyplot as plt

    fixes, table, ap = _analyze_data(a)
    ctx = features.Ctx(ap, fixes, table, None, {"x": a.x, "y": a.y})
    if spec["scope"] == "flight":
        if a.flight:
            ids = features.find_flight(table, a.flight)
            if not ids:
                sys.exit(f"no flight matches {a.flight!r}. Examples: {', '.join(list(table.index)[:8])}")
            if len(ids) > 1:
                sys.exit(f"{a.flight!r} matches {len(ids)} flights; use the full id: {', '.join(ids[:10])}")
            fid = ids[0]
        else:
            good = table[table["quality_pass"]] if table["quality_pass"].any() else table
            fid = good["observations"].idxmax()
            print(f"no --flight given; using {fid} (the longest flight)")
        g = fixes[fixes["flight_id"] == fid]
        ctx.features = table.loc[fid].to_dict()
        ctx.options["highlight"] = fid
        spec["fn"](g, ctx)
    else:
        ctx.options["highlight"] = features.find_flight(table, a.flight)[0] if a.flight and features.find_flight(table, a.flight) else None
        spec["fn"](table, ctx)
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(a.save, dpi=150, bbox_inches="tight")
        print(f"saved {a.save}")
    else:
        plt.show()


def cmd_find_airport(a):
    hits = sources.search_airports(a.query, a.limit)
    if hits.empty:
        sys.exit(f"no airports match {a.query!r}")
    for r in hits.itertuples(index=False):
        print(f"{r.ident:<8} {r.name}  ({r.municipality}, {r.iso_region}) · {r.type.replace('_', ' ')}"
              f"{' · IATA ' + r.iata_code if r.iata_code else ''}")


def cmd_demo(a):
    out = HERE / "data" / "demo_lax.csv"
    print("Fetching current flight tracks around LAX from OpenSky...")
    try:
        df = sources.fetch_opensky((33.4, -118.9, 34.4, -117.6), max_aircraft=a.max_aircraft)
    except Exception as e:  # rate limit / network: fall back to live recording
        print(f"OpenSky failed ({e}); recording 3 min of live traffic instead")
        df = sources.record_live(33.94, -118.40, 40, 3, 5, out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {out}: {_summary(df)}")
    _render(df, out.with_suffix(".html"), "ADS-B Playback — LAX", not a.no_open)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download ADS-B data from the internet")
    fs = f.add_subparsers(dest="source", required=True)
    o = fs.add_parser("opensky", help="flight tracks of aircraft currently in a box (instant)")
    o.add_argument("--bbox", required=True, help="lat_min,lon_min,lat_max,lon_max")
    o.add_argument("--max-aircraft", type=int, default=40)
    r = fs.add_parser("record", help="record live traffic around a point (adsb.fi / adsb.lol)")
    r.add_argument("--lat", type=float, required=True)
    r.add_argument("--lon", type=float, required=True)
    r.add_argument("--radius", type=float, default=40, help="nautical miles (max 250)")
    r.add_argument("--minutes", type=float, default=10)
    r.add_argument("--interval", type=float, default=5, help="seconds between polls")
    for sp in (o, r):
        sp.add_argument("-o", "--output", default=str(HERE / "data" / "tracks.csv"))
        sp.add_argument("--render", action="store_true", help="also write the HTML map next to the CSV")
        sp.add_argument("--open", action="store_true", help="open the map in a browser")
    f.set_defaults(func=cmd_fetch)

    ap = fs.add_parser("airport", help="flights departing from or arriving at an airfield")
    ap.add_argument("code", help="airport code, e.g. KAFF")
    ap.add_argument("--hours", type=float, default=12,
                    help="look-back window for OpenSky (anonymous access covers ~the current day)")
    ap.add_argument("--max-flights", type=int, default=100)
    ap.add_argument("--only", choices=["both", "departures", "arrivals"], default="both")
    ap.add_argument("--live", action="store_true",
                    help="record live (adsb.fi / adsb.lol) instead and detect takeoffs/landings yourself")
    ap.add_argument("--minutes", type=float, default=30, help="--live: how long to record")
    ap.add_argument("--radius", type=float, default=60, help="--live: capture radius in nm")
    ap.add_argument("--interval", type=float, default=5, help="--live: seconds between polls")
    ap.add_argument("-o", "--output")
    ap.add_argument("--open", action="store_true", help="open the map in a browser")
    ap.set_defaults(func=cmd_airport)

    rd = sub.add_parser("render", aliases=["view"],
                        help="load ADS-B file(s)/folder(s) from any source and build the HTML map "
                             "(`view` also opens it)")
    rd.add_argument("inputs", nargs="+", help="files, folders or .zip archives "
                    "(CSV/TSV/Excel/Parquet, readsb/tar1090/OpenSky JSON, GeoJSON, KML, GPX, SBS; .gz ok)")
    rd.add_argument("-o", "--output")
    rd.add_argument("--title")
    rd.add_argument("--icao", help="comma-separated ICAO hex codes to keep")
    rd.add_argument("--callsign", help="comma-separated callsign prefixes to keep (e.g. UAL,DAL)")
    rd.add_argument("--start", help="unix seconds or ISO time (UTC)")
    rd.add_argument("--end", help="unix seconds or ISO time (UTC)")
    rd.add_argument("--airport", help="airport code to mark on the map (adds runways, rings, airspace)")
    rd.add_argument("--no-enrich", action="store_true", help="skip aircraft type lookup and tow detection")
    rd.add_argument("--no-overlays", action="store_true", help="skip runways/rings/airspace overlays")
    rd.add_argument("--open", action="store_true")
    rd.set_defaults(func=cmd_render)

    def analysis_args(sp):
        sp.add_argument("inputs", nargs="*" if sp.prog.endswith("plot") else "+",
                        help="files, folders or .zip archives (same formats as `render`)")
        sp.add_argument("--icao", help="comma-separated ICAO hex codes to keep")
        sp.add_argument("--callsign", help="comma-separated callsign prefixes to keep")
        sp.add_argument("--start", help="unix seconds or ISO time (UTC)")
        sp.add_argument("--end", help="unix seconds or ISO time (UTC)")
        sp.add_argument("--airport", help="airport code: adds distance-from-airport and height-above-field features")
        sp.add_argument("--split-gap", type=float, default=30, metavar="MIN",
                        help="start a new flight after this many minutes without a fix (0 = off, default 30)")
        sp.add_argument("--min-fixes", type=int, default=5, help="drop flights with fewer fixes than this (default 5)")
        sp.add_argument("--cluster", action="store_true", help="cluster flights with DBSCAN (needs scikit-learn)")
        sp.add_argument("--cluster-features", help="comma-separated feature names to cluster on")
        sp.add_argument("--eps", type=float, default=0.5, help="DBSCAN eps (default 0.5)")
        sp.add_argument("--min-samples", type=int, default=5, help="DBSCAN min_samples (default 5)")

    an = sub.add_parser("analyze", help="per-flight features and graphs in an interactive dashboard")
    analysis_args(an)
    an.add_argument("-o", "--output")
    an.add_argument("--title")
    an.add_argument("--csv", help="also save the feature table (one row per flight) to this CSV")
    an.add_argument("--fixes-csv", help="also save every position fix with all metric columns to this CSV")
    an.add_argument("--combined-csv", help="save ONE csv: every ADS-B fix with its flight's features on each row")
    an.add_argument("--summary-csv", help="save ONE csv with one row per flight: aircraft type + every feature")
    an.add_argument("--point-metrics", action="store_true",
                     help="with --combined-csv, also include every other per-fix metric (vertical rate, turn rate, ...)")
    an.add_argument("--max-points", type=int, default=1500, help="max fixes drawn per flight (default 1500)")
    an.add_argument("--open", action="store_true", help="open the dashboard in a browser")
    an.set_defaults(func=cmd_analyze)

    ex = sub.add_parser("explore", help="two linked pages: each aircraft's geographic flight, and GMM/QDA clustering "
                                         "of any features you choose")
    analysis_args(ex)
    ex.add_argument("-o", "--output", help="output folder (default: <input>_explore)")
    ex.add_argument("--title")
    ex.add_argument("--clusters", type=int, default=3, help="number of clusters for GMM and K-Means (default 3)")
    ex.add_argument("--models", default=",".join(("gmm", "qda", "kmeans", "dbscan", "iforest", "svm", "gboost")),
                    help="comma-separated models to fit and show (default: all of gmm,qda,kmeans,dbscan,iforest,svm,gboost)")
    ex.add_argument("--outlier-fraction", type=float, default=0.05,
                    help="Isolation Forest: expected share of outlier flights (default 0.05)")
    ex.add_argument("--csv", help="also save the per-flight feature table to this CSV")
    ex.add_argument("--fixes-csv", help="also save every position fix with all metric columns to this CSV")
    ex.add_argument("--combined-csv", help="save ONE csv: every ADS-B fix with its flight's features on each row")
    ex.add_argument("--summary-csv", help="save ONE csv with one row per flight: aircraft type + every feature")
    ex.add_argument("--cluster-on", choices=("flights", "points"), default="flights",
                    help="what each dot on the clustering page is: one summary point per flight (default), "
                         "or every position fix")
    ex.add_argument("--max-cluster-points", type=int, default=2000,
                    help="with --cluster-on points: use at most this many fixes, spread over all flights (default 2000)")
    ex.add_argument("--point-metrics", action="store_true",
                     help="with --combined-csv, also include the per-fix metrics (dynamic heading, deviation, ...)")
    ex.add_argument("--no-enrich", action="store_true", help="skip the aircraft-type lookup")
    ex.add_argument("--open", action="store_true", help="open the flights page in a browser")
    ex.set_defaults(func=cmd_explore)

    sm = sub.add_parser("summarize", help="turn a combined/fixes CSV into a CSV with one row per flight")
    sm.add_argument("csv")
    sm.add_argument("-o", "--output", help="default: <csv>_summary.csv")
    sm.set_defaults(func=cmd_summarize)

    cl = sub.add_parser("cluster", help="clustering page straight from a CSV: flight summaries or every point")
    cl.add_argument("csv", help="a summary CSV (one row per flight) or a combined/fixes CSV (many rows per flight)")
    cl.add_argument("--on", choices=("flights", "points"), default="flights",
                    help="flights: one point per flight (default; a combined CSV is summarised first). "
                         "points: every position fix is a point (needs a combined/fixes CSV)")
    cl.add_argument("--features", help="comma-separated columns to use (default: all suitable numeric columns)")
    cl.add_argument("--max-cluster-points", type=int, default=2000,
                    help="with --on points: use at most this many fixes, spread over all flights (default 2000)")
    cl.add_argument("--clusters", type=int, default=3, help="number of clusters for GMM and K-Means (default 3)")
    cl.add_argument("--models", default=",".join(("gmm", "qda", "kmeans", "dbscan", "iforest", "svm", "gboost")))
    cl.add_argument("--eps", type=float, default=0.5, help="DBSCAN eps (default 0.5)")
    cl.add_argument("--min-samples", type=int, default=5, help="DBSCAN min_samples (default 5)")
    cl.add_argument("--outlier-fraction", type=float, default=0.05)
    cl.add_argument("-o", "--output")
    cl.add_argument("--title")
    cl.add_argument("--open", action="store_true")
    cl.set_defaults(func=cmd_cluster)

    pl = sub.add_parser("plot", help="matplotlib graphs, including your own (see my_features.py)")
    analysis_args(pl)
    pl.add_argument("--plot", default="overview", help="plot name (default overview; --list shows all)")
    pl.add_argument("--flight", help="flight id, ICAO hex or callsign (prefix) for flight plots")
    pl.add_argument("--x", help="feature for the x axis of the scatter plot")
    pl.add_argument("--y", help="feature for the y axis of the scatter plot")
    pl.add_argument("--save", help="save the figure to this image file instead of opening a window")
    pl.add_argument("--list", action="store_true", help="list available plots, metrics and features")
    pl.set_defaults(func=cmd_plot)

    fa = sub.add_parser("find-airport", help="look up airport codes by name, city or code")
    fa.add_argument("query", help='e.g. "air force academy", "colorado springs", KCOS')
    fa.add_argument("--limit", type=int, default=15)
    fa.set_defaults(func=cmd_find_airport)

    d = sub.add_parser("demo", help="fetch tracks around LAX and open the map")
    d.add_argument("--max-aircraft", type=int, default=40)
    d.add_argument("--no-open", action="store_true")
    d.set_defaults(func=cmd_demo)

    a = p.parse_args(argv)
    if a.cmd == "view":
        a.open = True
    a.func(a)


if __name__ == "__main__":
    main()
