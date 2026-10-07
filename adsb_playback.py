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


def cmd_render(a):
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
    first = Path(a.inputs[0])
    out = Path(a.output) if a.output else (first.parent / f"{first.name}.html" if first.is_dir()
                                           else first.with_suffix(".html"))
    ap = sources.lookup_airport(a.airport) if a.airport else None
    _render(df, out, a.title or out.stem, a.open, ap, enrich=not a.no_enrich, overlays=not a.no_overlays)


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
