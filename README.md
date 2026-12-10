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

## Analysing flights (features, graphs, all-flights view)
`analyze` turns the same data into per-flight numbers (duration, speeds, turn rate, climb rate, ...) and an
interactive dashboard. It works on anything `render` accepts, including the folders `fetch_day.py` writes.

```bash
python3 adsb_playback.py analyze data/globe/2026-10-08/KCOS --airport KCOS --open
python3 adsb_playback.py analyze logs/ --cluster --csv features.csv      # also cluster flights, export a table
```
The dashboard is one offline HTML file:
- **Flight list** (left): search, sort, filter to quality-pass flights, pick which feature to show. Up/Down keys step through it.
- **Selected flight:** every feature, four time-series charts (each has a dropdown to switch metric), and the
  track coloured by any metric.
- **All flights:** scatter plot (choose X, Y and colour), histogram, click a point to select that flight.

Matplotlib versions, including your own plots (`pip install -r requirements-analysis.txt` first):
```bash
python3 adsb_playback.py plot --list                                   # plots, metrics and features available
python3 adsb_playback.py plot folder/ --plot overview --flight UAL1234 # one flight; --save out.png to write a file
python3 adsb_playback.py plot folder/ --plot scatter --x max_speed_kt --y duration_min --cluster
```
Flights are split wherever an aircraft has no fix for 30 minutes (`--split-gap`). Altitude on the ground is left
blank so a takeoff from a high airfield doesn't look like a 6,000 ft climb. The "quality-pass" flag
(100+ fixes, 10+ minutes, mostly valid turn rates, no gap over 5 minutes) only marks flights, nothing is removed;
for short airport flights lower the thresholds (see `my_features.py`).

### Heading targets, deviations and `180_turns`
These are defined in `my_features.py` and are added to every position fix (the CSV from `--fixes-csv`) and
to every flight (the feature table). "Heading" is the reported ground track; the *final point* and *launch
point* are a flight's last and first fix.

| Column | Meaning |
|---|---|
| `dynamic_heading_deg` | ideal bearing from the current fix to the flight's final point (blank within 0.5 nm of it) |
| `dynamic_diff_deg` | dynamic heading minus current heading, -180 to +180 |
| `dynamic_max_abs_diff_deg` | the flight's largest absolute dynamic difference (unweighted), copied onto every fix |
| `launch_distance_nm`, `deviation_weight` | distance from the launch point (first fix), and the sigmoid weight for it: `1/(1+exp(-(d - 3)/1))`, about 0 at launch and rising to 1 (`WEIGHT_MIDPOINT_NM`, `WEIGHT_SCALE_NM`) |
| `deviation_1_deg` | Deviation 1 at each fix = weight x \|dynamic difference\| |
| `deviation_1_max_deg`, `deviation_1_mean_deg` | the flight's maximum and average Deviation 1 (airborne fixes), on every fix and as per-flight features |
| `static_heading_deg`, `static_diff_deg`, `static_max_abs_diff_deg` | the same steps using one fixed bearing from the launch point to the final point |
| `deviation_2_deg`, `deviation_2_max_deg`, `deviation_2_mean_deg` | Deviation 2 (weight x \|static difference\|) and its flight maximum and average |
| `180_turns` (per flight) | how many separate stretches the dynamic difference reached `TURN_AROUND_DEG` (150) or more |

### Two linked pages: flights and clustering
```bash
python3 adsb_playback.py explore data/globe/2026-10-08/KCOS --airport KCOS --open
python3 adsb_playback.py explore folder/ --clusters 4 --fixes-csv fixes.csv --csv flights.csv
```
This writes a folder with `map.html` (each aircraft's geographic flight, with the playback map described above)
and `clusters.html`; each links to the other. On the clustering page, pick any two flight features for X and Y and
seven models are drawn side by side. Click a point to see that flight's features.

| Model | Kind | What the card shows |
|---|---|---|
| GMM | unsupervised | cluster regions and boundaries |
| K-Means | unsupervised | nearest-centre regions, with the centres marked |
| DBSCAN | unsupervised | each flight coloured by cluster, noise in grey. DBSCAN has no boundary, so none is drawn |
| Isolation Forest | unsupervised outlier detection | the region where a flight would be flagged, and which flights are |
| QDA, SVM (RBF), Gradient Boosting | supervised | class regions learned from the labels (aircraft type, or whatever `aircraft_class()` in `my_features.py` returns), with training and cross-validated accuracy |

Useful options: `--clusters N` (GMM and K-Means), `--eps` / `--min-samples` (DBSCAN, in standardised units),
`--outlier-fraction` (Isolation Forest), and `--models gmm,qda,...` to fit only some models. Every pair of
features is fitted when the page is built, which takes a minute or more for the default feature list (fewer features
or fewer models is faster), and switching pairs on the page is instant. SVM, Gradient Boosting and Isolation
Forest are stored as a coarse decision grid per pair, so their boundaries are slightly stepped.

### One row per flight, or every point
Two views of the same data feed the clustering page:

| Mode | Each dot is | File |
|---|---|---|
| `flights` (default) | one flight, summarised: aircraft type + every feature | a summary CSV |
| `points` | one position fix, with its own speed, turn rate, deviation, ... | a combined / fixes CSV |

```bash
# write the one-row-per-flight CSV while analysing
python3 adsb_playback.py explore data/globe/2026-10-08/KCOS --airport KCOS --summary-csv flights_summary.csv
python3 adsb_playback.py analyze data/globe/2026-10-08/KCOS --airport KCOS --summary-csv flights_summary.csv

# or collapse an existing combined CSV, no recomputing
python3 adsb_playback.py summarize combined.csv -o flights_summary.csv

# cluster page on the flight summaries, or on every point (thinned to --max-cluster-points)
python3 adsb_playback.py cluster flights_summary.csv -o clusters.html
python3 adsb_playback.py cluster combined.csv --on points --max-cluster-points 2000 -o clusters_points.html
python3 adsb_playback.py explore folder/ --airport KCOS --cluster-on points
```
The summary CSV has `flight_id, callsign, icao24, reg, type, aircraft_class, origin, dest, start_time,
quality_pass`, then one column per feature. `aircraft_class` is what `aircraft_class()` in `my_features.py` returns
(the ICAO type by default) and is what QDA, SVM and Gradient Boosting learn. In `points` mode the per-fix columns
are used (speed, deviations, ...), and cross-validated accuracy keeps all of a flight's fixes in the same fold so a
model is never tested on a flight it trained on. Use `--features a,b,c` with `cluster` to pick the columns.

### Efficiency
`efficiency` = distance actually flown / the shortest (great-circle) distance from the flight's first fix to its
last. 1.0 is a perfectly direct flight, 2.0 means it flew twice as far as the straight line. It is blank when the
flight ends within 0.5 nm of where it began (a closed pattern has no meaningful ratio; change
`EFFICIENCY_MIN_STRAIGHT_NM`). The shortest distance alone is available as `straight_line_distance_nm` (add it
to `SELECTED_FEATURES` to show it).

### Choosing which features are shown
`SELECTED_FEATURES` at the bottom of `my_features.py` is the list of per-flight features kept in the dashboard,
the CSVs and the clustering page. Add a name to bring a feature back, delete a line to drop it, or set the
list to `None` to keep everything. The per-fix calculations they depend on are always computed, and the
`quality_pass` flag is still calculated from the full set of built-in checks.

### Adding your own features and graphs
Edit **`my_features.py`**; it is loaded automatically and you never need to touch another file.
- `@fix_metric`: a number for every position fix. It appears in every chart dropdown.
- `@flight_feature`: a number for each flight. It appears in the feature table, the scatter axes and the histogram.
- `@custom_plot`: your own matplotlib figure, run with `plot --plot NAME`.

```python
from features import fix_metric, flight_feature

@fix_metric("speed_mph", "Ground speed", "mph")
def speed_mph(df, ctx):                      # df: every flight's fixes; return one value per row
    return df["speed_kt"] * 1.15078

@flight_feature("max_speed_mph", "Max ground speed", "mph", digits=0)
def max_speed_mph(g, ctx):                   # g: ONE flight's fixes; return one number
    return g["speed_mph"].max()
```
The comments at the top of `my_features.py` list the columns available. Built-in definitions are in `features.py`.

## Tests
```bash
python3 -m unittest discover -s tests -v
```
The tests run offline and cover the file loaders, data cleaning, airport departure/arrival classification, tow detection, HTML rendering, and the feature calculations (`tests/test_analysis.py`).
