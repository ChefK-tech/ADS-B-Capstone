#!/usr/bin/env python3
"""Download ONE day of adsb.lol history and keep the traffic you care about at the airport(s) you choose.

    python fetch_day.py 2026-10-08 KCOS                      # complete flights that LAUNCHED from KCOS (default)
    python fetch_day.py 2026-10-08 KCOS KAFF --render --open
    python fetch_day.py 2026-10-08 --point 38.80,-104.70 --elev 6187 --launch-radius 5   # any point, not just an airport
    python fetch_day.py 2026-10-08 KCOS --mode area --radius 15   # old behaviour: traffic near the field, trimmed
    python fetch_day.py 2026-10-08 KCOS --local part.tar.aa part.tar.ab     # files you already downloaded

What it does
  1. Finds that day's release in github.com/adsblol/globe_history_2026 (prod, or staging if prod is
     missing/much smaller, as the repository README advises) and downloads its .tar.aa/.tar.ab parts.
  2. Streams through the archive WITHOUT extracting it to disk (only the traces/ folder is used).
  3. Default --mode departures: splits each aircraft's day into flights ("legs"), keeps every flight whose
     FIRST fix is at the airport (within --launch-radius nm, at most --launch-agl ft above the field) and
     that then climbs (at least --min-climb ft within 10 minutes), i.e. it took off from there. Each
     kept flight is written COMPLETE, from takeoff to wherever it ends, with nothing trimmed.
     The aircraft is then FOLLOWED BY ITS ICAO ADDRESS: if its track breaks (signal dropout, a "new leg"
     marker) while still airborne, the next piece of the same aircraft's track is joined on, as long as it
     resumes within --follow-gap minutes (default 30), in the air, at a believable distance. The flight
     ends when the aircraft lands (a "ground" fix or very low speed) or the track stays lost for longer.
     --mode area instead keeps aircraft that came within --radius nm and cuts them to --window nm.
  4. Writes the kept traces to  data/globe/<date>/<ICAO>_departures/  (or <ICAO>/ in area mode) in the
     format `adsb_playback.py render` already reads, and optionally builds the HTML map (--render).

Place this file next to adsb_playback.py (it imports sources.py, loaders.py and render.py).
Days are UTC days. A day's release is uploaded the following day, so "today" won't exist yet.
A flight that is still airborne at 00:00 UTC is cut there, because each day's archive holds only that day.
Data: adsb.lol, Open Database License (ODbL) -- keep the attribution if you share results.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
import tarfile
import time
import webbrowser
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from sources import _haversine_nm, lookup_airport, session

HERE = Path(__file__).parent
REPO = "adsblol/globe_history_2026"
API_TAG = f"https://api.github.com/repos/{REPO}/releases/tags/{{tag}}"
DOWNLOAD = f"https://github.com/{REPO}/releases/download/{{tag}}/{{name}}"
SERVERS = ("prod", "staging")
ARCHIVE_PART = re.compile(r"\.tar(\.[a-z]{2})?$")


# --------------------------------------------------------------------------- #
# 1. Find and download the release for a day
# --------------------------------------------------------------------------- #
def _probe(tag: str) -> list[dict] | None:
    """Fallback when the GitHub API is rate-limited: guess the split-part names (.tar.aa, .tar.ab, ...)."""
    found = []
    for letter in "abcdefghij":
        name = f"{tag}.tar.a{letter}"
        url = DOWNLOAD.format(tag=tag, name=name)
        r = session.head(url, allow_redirects=True, timeout=30)
        if r.status_code != 200:
            break
        found.append({"name": name, "size": int(r.headers.get("content-length", 0)), "url": url})
    return found or None


def _assets_for(day: date, server: str) -> tuple[str, list[dict] | None]:
    tag = f"v{day:%Y.%m.%d}-planes-readsb-{server}-0"
    r = session.get(API_TAG.format(tag=tag), timeout=30)
    if r.status_code == 404:
        return tag, None
    if r.status_code in (403, 429):  # unauthenticated API limit (60/hour)
        return tag, _probe(tag)
    r.raise_for_status()
    assets = [{"name": a["name"], "size": a["size"], "url": a["browser_download_url"]}
              for a in r.json().get("assets", []) if ARCHIVE_PART.search(a["name"])]
    return tag, sorted(assets, key=lambda a: a["name"]) or None


def choose_release(day: date, prefer: str = "prod") -> tuple[str, list[dict]]:
    """Pick prod or staging for the day. The README says to ignore one that is significantly smaller."""
    found = {}
    for server in SERVERS:
        tag, assets = _assets_for(day, server)
        if assets:
            found[server] = (tag, assets)
    if not found:
        sys.exit(f"No release found for {day}. Releases are uploaded the day after (UTC), and the "
                 f"repository only covers 2026. Check {'https://github.com/' + REPO + '/releases'}")
    sizes = {s: sum(a["size"] for a in v[1]) for s, v in found.items()}
    best = max(sizes, key=sizes.get)
    pick = prefer if prefer in found else best
    if pick != best and sizes[pick] < 0.8 * sizes[best]:
        print(f"  {pick} release is much smaller than {best} ({sizes[pick]/2**30:.1f} vs "
              f"{sizes[best]/2**30:.1f} GiB); using {best}")
        pick = best
    tag, assets = found[pick]
    print(f"Release {tag}: {len(assets)} part(s), {sizes[pick]/2**30:.2f} GiB")
    return tag, assets


def _progress(label: str, done: int, total: int, t0: float) -> None:
    rate = done / max(time.time() - t0, 1e-6) / 2**20
    pct = f"{100 * done / total:5.1f}%" if total else "  ?  "
    print(f"\r  {label}: {done / 2**30:6.2f} GiB {pct}  {rate:5.1f} MiB/s", end="", file=sys.stderr, flush=True)


def download(assets: list[dict], cache: Path) -> list[Path]:
    """Download each part (resuming a partial file when the server allows it)."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for a in assets:
        dest = cache / a["name"]
        if dest.exists() and (not a["size"] or dest.stat().st_size == a["size"]):
            print(f"  already have {a['name']}")
            paths.append(dest)
            continue
        tmp = dest.with_name(dest.name + ".part")
        pos = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        t0 = time.time()
        with session.get(a["url"], headers=headers, stream=True, timeout=60) as r:
            if r.status_code == 416 and pos and pos == a["size"]:   # nothing left to fetch
                tmp.replace(dest)
                paths.append(dest)
                continue
            r.raise_for_status()
            resumed = pos > 0 and r.status_code == 206
            done = pos if resumed else 0
            with open(tmp, "ab" if resumed else "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    _progress(a["name"], done, a["size"], t0)
        print(file=sys.stderr)
        if a["size"] and done != a["size"]:
            sys.exit(f"{a['name']}: got {done} bytes, expected {a['size']}. Run again to resume.")
        tmp.replace(dest)
        paths.append(dest)
    return paths


# --------------------------------------------------------------------------- #
# 2. Stream the split archive and filter traces
# --------------------------------------------------------------------------- #
class _Chain(io.RawIOBase):
    """Presents the split parts (.tar.aa, .tar.ab, ...) as one continuous stream, so the tar can be read
    without first joining the parts into a second multi-GB file."""

    def __init__(self, paths):
        self._paths, self._f, self.pos = list(paths), None, 0

    def readable(self):
        return True

    def readinto(self, b):
        while True:
            if self._f is None:
                if not self._paths:
                    return 0
                self._f = open(self._paths.pop(0), "rb")
            n = self._f.readinto(b)
            if n:
                self.pos += n
                return n
            self._f.close()
            self._f = None

    def close(self):
        if self._f:
            self._f.close()
        super().close()


def _alt_ft(v, elev: float) -> float:
    if v == "ground":
        return elev
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def trim_trace(d: dict, ap: dict, radius_nm: float, window_nm: float, max_agl: float | None) -> dict | None:
    """Return the trace cut down to points within window_nm of the airport, or None if the aircraft never
    came within radius_nm (and, if max_agl is set, below that height above the field).

    Trace points are [seconds_after_timestamp, lat, lon, alt_baro|"ground", gs, track, flags, ...]. When the
    aircraft leaves the window and comes back, the first point back gets the "new leg" flag (bit 2) so
    the map doesn't draw a straight line across the gap."""
    pts = d.get("trace") or []
    if not pts:
        return None
    lat = np.array([p[1] for p in pts], dtype=float)
    lon = np.array([p[2] for p in pts], dtype=float)
    dist = _haversine_nm(ap["lat"], ap["lon"], lat, lon)
    qualifies = dist <= radius_nm
    if max_agl is not None:
        agl = np.array([_alt_ft(p[3] if len(p) > 3 else None, ap["elev_ft"]) for p in pts]) - ap["elev_ft"]
        qualifies &= np.nan_to_num(agl, nan=np.inf) <= max_agl
    if not qualifies.any():
        return None
    keep = dist <= window_nm
    out, prev = [], False
    for p, k in zip(pts, keep):
        if k:
            if out and not prev:   # re-entered the window after leaving it
                p = list(p) + [None] * max(0, 7 - len(p))
                p[6] = (p[6] if isinstance(p[6], int) else 0) | 2
            out.append(p)
        prev = bool(k)
    return {**d, "trace": out}


LEG_GAP_S = 1800        # a silence longer than this (30 min) also starts a new flight, like features.split_on_gaps
CLIMB_WINDOW_S = 600    # the climb that proves a takeoff must happen within this long of the first fix
MIN_LEG_POINTS = 10


TAXI_LEAD_S = 300       # a takeoff's piece starts with at most this much of the taxi/ground roll before liftoff


def _on_ground(p) -> bool:
    """The transponder says the aircraft is on the ground (altitude "ground")."""
    return len(p) > 3 and p[3] == "ground"


def split_legs(pts: list) -> list[list]:
    """Split a trace into pieces ("legs"); follow_flights() then decides which pieces are flights.
    A new piece starts at
      * a point flagged "new leg" (bit 2) by readsb,
      * a silence longer than LEG_GAP_S, and
      * a LIFTOFF: the previous fix said "ground" and this one is airborne. The piece starts with the last
        TAXI_LEAD_S of ground/slow fixes before the liftoff, so launched_here() sees it start on the field.
    The liftoff rule matters at big, well-covered airports: an airliner is heard all through landing, taxi, the
    turnaround and the next takeoff, with no gap and no leg flag, so without it the departure was glued to the
    end of the arrival and never recognised as a takeoff (KDEN 2026-10-08: 158 of ~1,040 takeoffs found).
    Only the explicit "ground" report counts as a liftoff, not low speed, so a hovering helicopter isn't split."""
    if not pts:
        return []
    starts = [0]
    for i in range(1, len(pts)):
        p, q = pts[i - 1], pts[i]
        flags = q[6] if len(q) > 6 and isinstance(q[6], int) else 0
        if flags & 2 or q[0] - p[0] > LEG_GAP_S:
            starts.append(i)
        elif _on_ground(p) and not _on_ground(q):                 # liftoff
            j = i
            while j - 1 >= starts[-1] and (_on_ground(pts[j - 1]) or _gs(pts[j - 1]) < LAND_SPEED_KT) \
                    and q[0] - pts[j - 1][0] <= TAXI_LEAD_S:
                j -= 1
            if j > starts[-1]:
                starts.append(j)
    return [pts[a:b] for a, b in zip(starts, starts[1:] + [len(pts)])]


def launched_here(leg: list, ap: dict, radius_nm: float, agl_ft: float, climb_ft: float) -> bool:
    """True if this flight took off from the airport: it starts on the field (within radius_nm, at most
    agl_ft above it, "ground" counts as 0) and then climbs at least climb_ft within CLIMB_WINDOW_S.
    A flight that merely STARTS low near the field while descending (an arrival first heard on final)
    never climbs, so it is rejected."""
    if len(leg) < MIN_LEG_POINTS:
        return False
    first = leg[0]
    try:
        d0 = float(_haversine_nm(ap["lat"], ap["lon"], float(first[1]), float(first[2])))
    except (TypeError, ValueError):
        return False
    a0 = _alt_ft(first[3] if len(first) > 3 else None, ap["elev_ft"]) - ap["elev_ft"]
    if d0 > radius_nm or not a0 <= agl_ft:          # NaN altitude fails this test too
        return False
    t0 = first[0]
    best = max((_alt_ft(p[3] if len(p) > 3 else None, ap["elev_ft"]) - ap["elev_ft"]
                for p in leg if p[0] - t0 <= CLIMB_WINDOW_S), default=np.nan)
    return bool(best >= a0 + climb_ft)


LAND_SPEED_KT = 40      # a leg whose last fix is on the ground or slower than this ended with a landing
MAX_PLAUSIBLE_KT = 450  # a resumed track can't be farther from where it was lost than this speed allows


def _gs(p) -> float:
    try:
        return float(p[4])
    except (TypeError, ValueError, IndexError):
        return np.nan


def ended_on_ground(leg: list) -> bool:
    """The leg's last fix says the aircraft was on the ground or crawling, i.e. the flight is over."""
    last = leg[-1]
    return (len(last) > 3 and last[3] == "ground") or _gs(last) < LAND_SPEED_KT


def continues(prev: list, nxt: list, follow_gap_s: float) -> bool:
    """Is `nxt` the same flight picking up again after `prev` lost the track? It must resume within follow_gap_s,
    be airborne and moving, and be no farther from where the track was lost than the aircraft could have flown."""
    dt = nxt[0][0] - prev[-1][0]
    if dt < 0 or dt > follow_gap_s:
        return False
    first = nxt[0]
    if (len(first) > 3 and first[3] == "ground") or _gs(first) < LAND_SPEED_KT:
        return False
    try:
        dist = float(_haversine_nm(float(prev[-1][1]), float(prev[-1][2]), float(first[1]), float(first[2])))
    except (TypeError, ValueError):
        return False
    return dist <= MAX_PLAUSIBLE_KT * dt / 3600 + 1.0


def follow_flights(legs: list[list], ap: dict, radius_nm: float, agl_ft: float, climb_ft: float,
                   follow_gap_s: float = LEG_GAP_S) -> list[list]:
    """Group an aircraft's legs into complete flights. A leg that launched from the point starts a flight; later
    legs of the same aircraft are appended while the flight was still airborne when its track was lost."""
    flights, i = [], 0
    while i < len(legs):
        if not launched_here(legs[i], ap, radius_nm, agl_ft, climb_ft):
            i += 1
            continue
        chain = [legs[i]]
        i += 1
        while i < len(legs) and follow_gap_s > 0 and not ended_on_ground(chain[-1]) \
                and continues(chain[-1], legs[i], follow_gap_s):
            chain.append(legs[i])
            i += 1
        flights.append(chain)
    return flights


def departure_trace(d: dict, ap: dict, radius_nm: float, agl_ft: float, climb_ft: float,
                    follow_gap_s: float = LEG_GAP_S) -> dict | None:
    """The aircraft's trace reduced to the complete flights that launched from the point (None if none).
    Pieces of one flight that were split by a track dropout are joined into a single flight."""
    flights = follow_flights(split_legs(d.get("trace") or []), ap, radius_nm, agl_ft, climb_ft, follow_gap_s)
    if not flights:
        return None
    out = []
    for chain in flights:
        for k, leg in enumerate(chain):
            first = list(leg[0]) + [None] * max(0, 7 - len(leg[0]))
            flags = first[6] if isinstance(first[6], int) else 0
            first[6] = (flags | 2) if k == 0 else (flags & ~2)    # new flight at the start; none mid-flight
            out.extend([first] + leg[1:])
    return {**d, "trace": out}


class Target:
    """One airport being extracted: where to write, and how to decide what to keep."""

    def __init__(self, ap: dict, out_dir: Path, radius_nm: float, window_nm: float, max_agl: float | None):
        self.ap, self.out_dir, self.radius, self.window, self.max_agl = ap, out_dir, radius_nm, window_nm, max_agl
        self.kept = 0
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("trace_*.json"):   # don't mix with an earlier run's output
            old.unlink()

    def offer(self, d: dict, filename: str) -> None:
        trimmed = trim_trace(d, self.ap, self.radius, self.window, self.max_agl)
        if trimmed:
            (self.out_dir / filename).write_text(json.dumps(trimmed, separators=(",", ":")), encoding="utf-8")
            self.kept += 1


class DepartureTarget(Target):
    """Keeps complete flights that launched from the airport (nothing trimmed)."""

    def __init__(self, ap: dict, out_dir: Path, radius_nm: float, agl_ft: float, climb_ft: float,
                 follow_gap_s: float = LEG_GAP_S):
        super().__init__(ap, out_dir, radius_nm, radius_nm, None)
        self.agl_ft, self.climb_ft, self.follow_gap_s = agl_ft, climb_ft, follow_gap_s

    def offer(self, d: dict, filename: str) -> None:
        kept = departure_trace(d, self.ap, self.radius, self.agl_ft, self.climb_ft, self.follow_gap_s)
        if kept:
            (self.out_dir / filename).write_text(json.dumps(kept, separators=(",", ":")), encoding="utf-8")
            self.kept += 1


def scan(parts: list[Path], targets: list[Target]) -> None:
    """Read the tar once; hand every trace file to each target."""
    total = sum(p.stat().st_size for p in parts)
    chain = _Chain(parts)
    scanned = bad = 0
    t0 = time.time()
    with tarfile.open(fileobj=io.BufferedReader(chain, 1 << 20), mode="r|*") as tar:
        for m in tar:
            if not m.isfile():
                continue
            path = Path(m.name)
            if "traces" not in path.parts or not path.name.startswith("trace_") \
                    or not path.name.endswith((".json", ".json.gz")):
                continue   # skips the heatmap/ replay files, which this tool can't read
            try:
                raw = tar.extractfile(m).read()
                if raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                d = json.loads(raw)
                name = path.name[:-3] if path.name.endswith(".gz") else path.name
                for t in targets:
                    t.offer(d, name)
            except (OSError, EOFError, ValueError, IndexError, TypeError, KeyError):
                bad += 1
            scanned += 1
            if scanned % 2000 == 0:
                hits = ", ".join(f"{t.ap['icao']} {t.kept}" for t in targets)
                el = time.time() - t0
                print(f"\r  scanned {scanned:,} aircraft ({100 * chain.pos / max(total, 1):4.1f}% of archive, "
                      f"{el/60:4.1f} min) kept: {hits}   ", end="", file=sys.stderr, flush=True)
    print(f"\n  scanned {scanned:,} aircraft traces ({bad} unreadable, skipped)", file=sys.stderr)


# --------------------------------------------------------------------------- #
# 3. Command line
# --------------------------------------------------------------------------- #
def _parse_day(s: str) -> date:
    try:
        day = datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        sys.exit(f"date must look like 2026-10-08, got {s!r}")
    if day >= datetime.now(timezone.utc).date():
        sys.exit(f"{day} isn't finished yet (UTC). The release is uploaded the day after; pick an earlier day.")
    return day


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("date", help="UTC day, YYYY-MM-DD")
    p.add_argument("airports", nargs="*", help="one or more airport codes (ICAO/IATA/local), e.g. KCOS KAFF")
    p.add_argument("--point", action="append", metavar="LAT,LON",
                   help="a point instead of (or as well as) an airport code; repeatable. Needs --elev")
    p.add_argument("--elev", type=float, help="ground elevation in ft of the --point(s)")
    p.add_argument("--mode", choices=("departures", "area"), default="departures",
                   help="departures (default): complete flights that took off from the airport; "
                        "area: traffic near the airport, trimmed to --window")
    p.add_argument("--launch-radius", type=float, default=3,
                   help="departures: a flight's first fix must be within this many nm of the airport (default 3)")
    p.add_argument("--launch-agl", type=float, default=1000,
                   help="departures: ...and at most this many ft above the field (default 1000)")
    p.add_argument("--min-climb", type=float, default=500,
                   help="departures: ...and it must then climb at least this many ft within 10 minutes (default 500)")
    p.add_argument("--follow-gap", type=float, default=30, metavar="MIN",
                   help="departures: rejoin an aircraft's track after a dropout shorter than this many minutes while "
                        "it is still airborne (default 30; 0 = don't join). Raise --split-gap in analyze to match")
    p.add_argument("--radius", type=float, default=10,
                   help="area mode: keep aircraft that came within this many nm (default 10)")
    p.add_argument("--window", type=float, default=30,
                   help="area mode: keep only track points within this many nm of the airport (default 30)")
    p.add_argument("--max-agl", type=float, default=5000,
                   help="area mode: ...and below this many ft above the field (default 5000; filters out overflights)")
    p.add_argument("--all-altitudes", action="store_true", help="area mode: ignore --max-agl (keep overflights too)")
    p.add_argument("--server", choices=SERVERS, default="prod", help="which release to prefer (default prod)")
    p.add_argument("--out", default=str(HERE / "data" / "globe"), help="output root folder")
    p.add_argument("--cache", default=str(HERE / "data" / "globe_cache"), help="where the big download goes")
    p.add_argument("--keep-download", action="store_true", help="keep the archive parts (to reuse for other airports)")
    p.add_argument("--local", nargs="+", metavar="PART", help="use archive parts you already downloaded")
    p.add_argument("--render", action="store_true", help="also build the HTML map")
    p.add_argument("--open", action="store_true", help="open the map in a browser (implies --render)")
    a = p.parse_args(argv)

    day = _parse_day(a.date)
    window = max(a.window, a.radius)
    max_agl = None if a.all_altitudes else a.max_agl

    airports = [lookup_airport(c) for c in a.airports]
    for text in a.point or []:
        try:
            lat, lon = (float(x) for x in text.split(","))
        except ValueError:
            sys.exit(f"--point must look like 38.80,-104.70, got {text!r}")
        if a.elev is None:
            sys.exit("--point needs --elev (the ground elevation in feet), used to tell takeoffs from overflights")
        airports.append({"icao": f"PT_{lat}_{lon}", "name": f"point {lat},{lon}", "lat": lat, "lon": lon,
                         "elev_ft": a.elev})
    if not airports:
        sys.exit("give at least one airport code, or --point LAT,LON --elev FT")
    targets = []
    for ap in airports:
        print(f"{ap['icao']} {ap['name']} ({ap['lat']:.4f}, {ap['lon']:.4f}, elev {ap['elev_ft']:.0f} ft)")
        if a.mode == "departures":
            targets.append(DepartureTarget(ap, Path(a.out) / str(day) / f"{ap['icao']}_departures",
                                           a.launch_radius, a.launch_agl, a.min_climb, a.follow_gap * 60))
        else:
            targets.append(Target(ap, Path(a.out) / str(day) / ap["icao"], a.radius, window, max_agl))

    if a.local:
        parts = sorted(Path(x) for x in a.local)
        missing = [str(x) for x in parts if not x.exists()]
        if missing:
            sys.exit(f"not found: {', '.join(missing)}")
    else:
        tag, assets = choose_release(day, a.server)
        parts = download(assets, Path(a.cache))

    print("Filtering (reads the whole archive once; this takes a while)...")
    scan(parts, targets)

    if not a.local and not a.keep_download:
        for part in parts:
            part.unlink(missing_ok=True)

    for t in targets:
        icao = t.ap["icao"]
        print(f"{icao}: kept {t.kept} aircraft -> {t.out_dir}")
        if not t.kept:
            print("  nothing matched; " + ("try a larger --launch-radius / --launch-agl, or check the date"
                  if a.mode == "departures" else "try a larger --radius or --all-altitudes, or check the date"))
            continue
        if a.render or a.open:
            import loaders
            from render import render_html
            df = loaders.load_path(t.out_dir, verbose=False)
            html = render_html(df, t.out_dir.parent / f"{t.out_dir.name}_{day}.html", f"{t.out_dir.name} {day}", t.ap)
            print(f"  wrote {html} ({html.stat().st_size / 1024:.0f} KB)")
            if a.open:
                webbrowser.open(html.resolve().as_uri())
        else:
            print(f'  view it: python adsb_playback.py explore "{t.out_dir}" --airport {icao} --open')


if __name__ == "__main__":
    main()
