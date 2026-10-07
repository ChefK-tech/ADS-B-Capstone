# ADS-B Playback

Fetch ADS-B traffic and turn it into a self-contained HTML map you can play back, inspect, edit and export.

```bash
pip install -r requirements.txt
```

## Choosing the airfield
The airfield is the code right after `fetch airport`. Replace `KAFF` with any code:

```bash
python3 adsb_playback.py fetch airport KAFF --hours 12 --open    # USAF Academy
python3 adsb_playback.py fetch airport KCOS --hours 6 --open     # Colorado Springs
python3 adsb_playback.py fetch airport COS --live --minutes 30   # IATA, GPS and local codes work too
```

You can look up a code by name or city:

```bash
python3 adsb_playback.py find-airport "colorado springs"
```

When you load your own data (below), add `--airport CODE` to centre the map on that field. It also:
- marks the field and shows its elevation
- draws runways, range rings and airspace
- adds the "above the field" figures to the stats and chart

## Getting data
- **OpenSky (airport flights).** Use `fetch airport CODE --hours N`. Anonymous access covers roughly the current day.
- **Live recording.** Use `fetch airport CODE --live --minutes N`. It uses adsb.fi and falls back to adsb.lol, and detects takeoffs and landings itself.
- **Area snapshot.** Use `fetch opensky --bbox lat_min,lon_min,lat_max,lon_max`. It returns the current flights in that box.
- **Live recording around a point.** Use `fetch record --lat .. --lon .. --radius NM --minutes N`.

Fetch output goes to `data/` (git-ignored) as a CSV plus an HTML map.

## Loading data from other sources
```bash
python3 adsb_playback.py view ~/Downloads/flight.csv --airport KAFF     # build the map and open it
python3 adsb_playback.py render ~/adsb_logs/ -o logs.html                # a whole folder
python3 adsb_playback.py render a.csv b.kml traces.zip --icao a339a5     # mix files, then filter
```
The format is detected from each file's contents, so the extension doesn't need to be right.

| Format | Examples |
|---|---|
| CSV / TSV / any delimiter, Excel `.xlsx`, Parquet | FlightRadar24 exports (including the combined `Position` column), OpenSky Trino/Impala state vectors (metric units are converted), ADS-B Exchange-style tables, this tool's own CSV exports |
| readsb / dump1090 `aircraft.json` | single snapshots, or a folder of `history_*.json` from your own receiver |
| tar1090 / ADS-B Exchange trace files | `trace_full_<hex>.json` (gzipped or not); "new leg" markers split flights |
| OpenSky REST JSON | `states/all` and `tracks/all` responses |
| JSON lines / lists of records | any objects with time, lat and lon fields |
| GeoJSON, KML (`gx:Track`), GPX | including this tool's own exports, so edited tracks round-trip |
| SBS / BaseStation | port 30003 logs |
| `.gz`, `.zip`, folders | unpacked and read file by file; unreadable files are skipped and listed |

Columns are matched by common names, for example:
- time / timestamp / UTC
- hex / icao24
- lat / latitude
- altitude / baroaltitude
- gs / speed / velocity
- track / heading

Times can be Unix seconds or milliseconds, or ISO dates. A separate date column is joined with a time-of-day column. If a file isn't recognised, the error lists the columns it found.

## The map
- **Playback:** use the play button, time slider and speed control. Space plays or pauses, and ← / → step 10 s (60 s with Shift). Trails can show the whole flight or only the last few minutes.
- **Colour** by altitude, aircraft type, or individual aircraft. Gliders get a glider icon.
- **Aircraft list:** filter by text (callsign, type, registration or hex code) or by kind (gliders, powered aircraft, aerotow flights). Click a name to follow that aircraft.
- **Click a track** to open its details panel. It contains:
  - an altitude profile; click or drag it to scrub playback
  - aerotow info
  - summary statistics
  - every position fix; click one to jump to it
- **Aerotows:** a glider is paired with the powered aircraft it flew in formation with after takeoff. The release point is marked on the map and the chart.
- **Edit a track** (✎ in the details panel): delete fixes from the table or by clicking them on the map, trim before or after a fix, undo, or reset. Edits are saved in your browser and used by every export.
- **Export** one track or every visible track as CSV, KML (Google Earth: 3-D path with a time slider), GeoJSON or GPX. Exported CSVs can be re-rendered with `render`.
- **Overlays** (layer button, top left; only when an airport is given): runways, 5/10/20 nm range rings, and FAA Class B/C/D/E airspace (US only).

## Data sources
| What | Source |
|---|---|
| Flight tracks, airport arrivals/departures | OpenSky Network REST API. Set `OPENSKY_CLIENT_ID` / `OPENSKY_CLIENT_SECRET` for access beyond today. |
| Live positions | adsb.fi open data, with adsb.lol as fallback |
| Aircraft type / registration | wiedehopf/tar1090-db (cached in `data/`) |
| Airports, runways | OurAirports (cached in `data/`) |
| Airspace | FAA ADDS Class Airspace feature service |

**Caveats:**
- Altitudes are barometric pressure altitude, so heights "above the field" are approximate.
- OpenSky track altitudes are coarse, roughly in 1,000 ft steps.
- OpenSky assigns arrival airports late, often hours after landing.

## Tests
```bash
python3 -m unittest discover -s tests -v
```
The tests run offline and cover the file loaders, data cleaning, airport departure/arrival classification, tow detection and HTML rendering.
