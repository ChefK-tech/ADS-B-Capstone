"""Synthetic aircraft traces in the tar1090/readsb trace format, for the offline tests."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

AFF = (38.9697, -104.8128, 6572.0)   # lat, lon, elevation_ft


def simulate(phases, lat, lon, alt, speed, heading, dt=5.0, on_ground_first=0):
    """phases: list of (seconds, turn_rate_deg_s, climb_fpm, target_speed_kt). Returns trace points."""
    pts, t = [], 0.0
    for i in range(on_ground_first):                       # sitting on the field
        pts.append([t, lat, lon, "ground", 0.0, heading, 0, None, None])
        t += dt
    for secs, turn, climb, vtarget in phases:
        for _ in range(int(secs / dt)):
            heading = (heading + turn * dt) % 360
            speed += max(-3.0 * dt, min(3.0 * dt, vtarget - speed)) * 0.2
            alt += climb * dt / 60
            d = speed * dt / 3600                          # nm travelled
            lat += d * math.cos(math.radians(heading)) / 60
            lon += d * math.sin(math.radians(heading)) / (60 * math.cos(math.radians(lat)))
            pts.append([round(t, 1), round(lat, 5), round(lon, 5), round(alt / 25) * 25, round(speed, 1),
                        round(heading, 1), 0, round(climb), None])
            t += dt
    return pts


def trace(icao, pts, ts=1_790_000_000, typ="C172", reg="N1", call="", leg_flag=True, offset=0.0):
    out = [list(p) for p in pts]
    for p in out:
        p[0] = round(p[0] + offset, 1)
    if leg_flag and out:
        out[0][6] |= 2
        if out[0][8] is None:
            out[0][8] = None
    if call and out:
        out[0][8] = {"flight": call.ljust(8)}
    return {"icao": icao, "r": reg, "t": typ, "timestamp": ts, "trace": out}


def make_traces(folder: str | Path, n_patterns=12, n_cruise=8, n_orbit=6, seed=1) -> list[str]:
    """Write a folder of trace files; returns their ICAO codes."""
    rnd = random.Random(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    icaos = []

    def save(d):
        (folder / f"trace_full_{d['icao']}.json").write_text(json.dumps(d))
        icaos.append(d["icao"])

    n = 0
    for _ in range(n_patterns):          # takeoff, rectangular pattern laps, landing
        n += 1
        lat, lon, elev = AFF
        phases = [(60, 0, rnd.uniform(400, 800), 70), (90, 0, rnd.uniform(500, 900), rnd.uniform(75, 95))]
        for _lap in range(rnd.randint(2, 4)):
            tr = rnd.uniform(2.0, 4.0)
            phases += [(30, 0, 0, 90), (30, tr, 0, 90), (60, 0, 0, 90), (30, tr, -200, 85), (50, 0, -300, 75)]
        pts = simulate(phases, lat, lon, elev, 0, rnd.choice([0, 90, 180, 270]), on_ground_first=6)
        save(trace(f"a{n:05x}", pts, typ="C172", reg=f"N{100+n}", call=f"TWR{n:03d}"))
    for _ in range(n_cruise):            # fast, straight, high
        n += 1
        pts = simulate([(120, 0, 2500, 280), (rnd.choice([900, 1500, 2100]), rnd.uniform(-0.02, 0.02), rnd.uniform(-100, 100), rnd.uniform(420, 480)), (120, 0, -1500, 280)],
                       39.5, -105.5, 9000, 250, rnd.uniform(0, 360))
        save(trace(f"b{n:05x}", pts, typ="B738", reg=f"N{200+n}", call=f"UAL{n:04d}"))
    for _ in range(n_orbit):             # continuous turn, like a survey or training area
        n += 1
        pts = simulate([(60, 0, 500, 90), (rnd.choice([900, 1200, 1500]), rnd.choice([-3.0, 3.0]) * rnd.uniform(0.6, 1.0), rnd.uniform(-60, 60), rnd.uniform(75, 100))],
                       38.8, -104.9, 7000, 80, rnd.uniform(0, 360))
        save(trace(f"c{n:05x}", pts, typ="DA40", reg=f"N{300+n}", call=f"ORB{n:03d}"))
    # a day with a 40-minute gap and no new-leg flag: should split into two flights
    a = simulate([(300, 0, 800, 100), (300, 2.0, 0, 100)], 39.0, -104.8, 7000, 90, 10)
    b = simulate([(300, 0, 0, 100), (300, -2.0, -500, 100)], 39.1, -104.7, 9000, 90, 200)
    n += 1
    gap = a[-1][0] + 40 * 60
    pts = a + [[p[0] + gap, *p[1:]] for p in b]
    save(trace(f"d{n:05x}", pts, typ="SR22", reg="N999", call="GAP1", leg_flag=False))
    return icaos
