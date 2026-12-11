"""MY FEATURES -- the file where you add your own features and graphs.

Everything you register here is picked up automatically by
    python adsb_playback.py analyze ...     (interactive dashboard)
    python adsb_playback.py plot ...        (matplotlib graphs)
You never have to touch the other files. Save this file, rerun the command, and your additions appear.

There are three things you can add:

  1. @fix_metric       a number for EVERY position fix       -> becomes a chart you can pick in the dashboard
  2. @flight_feature   a number for EACH FLIGHT              -> becomes a row in the feature table, an axis on
                                                               the all-flights scatter plot, and a histogram
  3. @custom_plot      your own matplotlib figure             -> run with `adsb_playback.py plot --plot NAME`

What your functions receive (all are pandas DataFrames / Series; see features.py for the built-ins):

  fix metric      def f(df, ctx)  df = every flight's fixes, sorted by flight_id then time. Return one value
                                  per row. Columns you can use:
                                    time (unix s), lat, lon, alt_ft, speed_kt, track_deg, flight_id, callsign, ...
                                    plus the built-in metrics: altitude_ft (blank on the ground), on_ground,
                                    dt_s, vertical_rate_fpm, turn_rate_deg_s, acceleration_kt_s, and
                                    dist_airport_nm / agl_ft when you pass --airport.
                                  Tip: for "change per second" use rate_per_s(df, df["some_column"]).
  flight feature  def f(g, ctx)   g = ONE flight's fixes (same columns). Return ONE number.
  custom plot     def f(data, ctx) data = one flight's fixes (scope="flight") or the feature table
                                  (scope="all"). ctx.features = the chosen flight's features (flight plots),
                                  ctx.airport, ctx.table, ctx.fixes, ctx.options.

Import matplotlib INSIDE your plot functions (as below) so the dashboard still works without it.
If one of your functions has a bug you get a warning and a blank value, not a crash.
"""
import numpy as np
import pandas as pd

import features
from sources import _haversine_nm
from features import custom_plot, fix_metric, flight_feature, rate_per_s  # noqa: F401  (rate_per_s: handy)


# --------------------------------------------------------------------------- #
# Working examples. Edit, copy or delete them.
# --------------------------------------------------------------------------- #

# 1. A new per-fix metric: ground speed in mph. It shows up in every chart dropdown in the dashboard.
@fix_metric("speed_mph", "Ground speed", "mph")
def speed_mph(df, ctx):
    return df["speed_kt"] * 1.15078


# 2. A new per-flight feature built from a per-fix metric: the fastest the flight went, in mph.
@flight_feature("max_speed_mph", "Max ground speed", "mph", digits=0)
def max_speed_mph(g, ctx):
    return g["speed_mph"].max()


# 3. A feature that uses a rule of thumb: share of the airborne time spent in a turn steeper than
#    standard rate (3 deg/s). Useful for telling pattern work from straight-line cruising.
@flight_feature("share_turning", "Share of time turning > 3 deg/s", "", digits=2)
def share_turning(g, ctx):
    turn = g.loc[~g["on_ground"], "turn_rate_deg_s"].dropna().abs()
    return float((turn > 3).mean()) if len(turn) else np.nan


# 4. A custom matplotlib graph for one flight: speed against altitude. Run it with
#       python adsb_playback.py plot data/globe/2026-10-08/KCOS --airport KCOS --plot speed_vs_altitude --flight UAL
@custom_plot("speed_vs_altitude", scope="flight", description="Ground speed against altitude for one flight")
def speed_vs_altitude(g, ctx):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    plt.scatter(g["altitude_ft"], g["speed_kt"], c=g["time"], s=10)
    plt.xlabel("Altitude (ft)")
    plt.ylabel("Ground speed (kt)")
    plt.title(f"{g['callsign'].iloc[0] or g['icao24'].iloc[0]}: speed vs altitude (colour = time)")
    plt.colorbar(label="Unix time")
    plt.grid(alpha=0.3)


# --------------------------------------------------------------------------- #
# Capstone features: turn rate speed, vertical turn rate, deviation 1, deviation 2
# --------------------------------------------------------------------------- #
TURN_MIN_DEG_S = 3.0        # a fix counts as "in a turn" at or above this |turn rate| (standard rate = 3 deg/s)
DEV_MIN_DIST_NM = 0.5       # bearing to a point closer than this is meaningless (noise), so deviation is blank


def _bearing_deg(lat1, lon1, lat2, lon2):
    """Initial great-circle bearing (0-360, clockwise from north) from point 1 to point 2. Vectorised."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def _wrap180(angle):
    """Signed difference folded into -180..+180 (so 359 vs 1 degree is -2, not 358)."""
    return ((angle + 180) % 360) - 180


def _flight_ends(df):
    """Launch (first fix) and land (last fix) lat/lon of each flight, broadcast to every row."""
    grp = df.groupby("flight_id", sort=False)
    return (grp["lat"].transform("first"), grp["lon"].transform("first"),
            grp["lat"].transform("last"), grp["lon"].transform("last"))


def _airborne_only(g, col):
    return g.loc[~g["on_ground"], col].dropna()


# 5. Turn rate speed: the fastest change in bearing, in deg/s, over the airborne part of the flight.
#    (Per-fix turn rate already exists as "turn_rate_deg_s"; this is its peak. The built-in
#    max_abs_turn_rate_deg_s also counts ground fixes, which this one skips.)
@flight_feature("max_turn_rate_speed_deg_s", "Turn rate speed (fastest bearing change)", "deg/s", digits=2)
def max_turn_rate_speed(g, ctx):
    s = _airborne_only(g, "turn_rate_deg_s").abs()
    return float(s.max()) if len(s) else np.nan


# 6. Vertical turn rate: how fast the altitude changes WHILE turning (blank when not turning).
@fix_metric("vertical_turn_rate_fpm", "Vertical rate while turning", "ft/min")
def vertical_turn_rate(df, ctx):
    turning = df["turn_rate_deg_s"].abs() >= TURN_MIN_DEG_S
    return df["vertical_rate_fpm"].where(turning & ~df["on_ground"])


@flight_feature("mean_vertical_turn_rate_fpm", "Mean vertical rate while turning", "ft/min", digits=0)
def mean_vertical_turn_rate(g, ctx):
    s = g["vertical_turn_rate_fpm"].dropna()
    return float(s.mean()) if len(s) else np.nan          # signed: negative = descending in turns


@flight_feature("turn_altitude_change_ft", "Net altitude change during turns", "ft", digits=0)
def turn_altitude_change(g, ctx):
    # sum of (vertical rate x time between fixes) over the fixes that are in a turn
    v = g["vertical_turn_rate_fpm"]
    ft = (v * g["dt_s"] / 60).where(v.notna())
    return float(ft.sum()) if v.notna().any() else np.nan


@flight_feature("altitude_per_turn_deg_ft", "Altitude change per degree turned", "ft/deg", digits=2)
def altitude_per_degree_turned(g, ctx):
    v = g["vertical_turn_rate_fpm"]
    turned = (g["turn_rate_deg_s"].abs() * g["dt_s"]).where(v.notna()).sum()   # total degrees turned
    ft = (v * g["dt_s"] / 60).where(v.notna()).sum()
    return float(ft / turned) if turned > 0 else np.nan


# --- Heading targets -------------------------------------------------------------------------------------
# "Heading" below is the reported ground track (track_deg); the data has no separate magnetic heading.
# "Final point" / "launch point" are the flight's own last / first fix.
TURN_AROUND_DEG = 150.0     # |dynamic difference| at or above this = the aircraft is pointing (nearly) away from
                            # its final point; each separate stretch of fixes like that is counted as one "180 turn"


# Deviation is WEIGHTED by how far the aircraft is from its launch point (the flight's first fix), using a
# sigmoid so that fixes near the start count for almost nothing and fixes far from it count fully:
#       weight(d) = 1 / (1 + exp(-(d - WEIGHT_MIDPOINT_NM) / WEIGHT_SCALE_NM)),   d = nm from the launch point
# weight is 0.5 at WEIGHT_MIDPOINT_NM and approaches 1 as d grows; WEIGHT_SCALE_NM sets how sharp the rise is.
# (A plain 1/(1+e^-d) is already 0.5 at d = 0, so the midpoint shifts the curve to start near 0.)
WEIGHT_MIDPOINT_NM = 3.0
WEIGHT_SCALE_NM = 1.0


def deviation_weight_at(d_nm):
    """Sigmoid weight for a distance (nm) from the launch point."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(d_nm, dtype=float) - WEIGHT_MIDPOINT_NM) / WEIGHT_SCALE_NM))


def _flight_max(df, values):
    """Each flight's maximum of `values` over its airborne fixes, copied onto every fix of that flight."""
    return values.where(~df["on_ground"]).groupby(df["flight_id"]).transform("max")


def _flight_mean(df, values):
    """Each flight's mean of `values` over its airborne fixes, copied onto every fix of that flight."""
    return values.where(~df["on_ground"]).groupby(df["flight_id"]).transform("mean")


@fix_metric("launch_distance_nm", "Distance from launch point", "nm")
def launch_distance(df, ctx):
    lat1, lon1, _, _ = _flight_ends(df)
    return pd.Series(_haversine_nm(lat1.to_numpy(), lon1.to_numpy(), df["lat"].to_numpy(), df["lon"].to_numpy()),
                     index=df.index)


@fix_metric("deviation_weight", "Deviation weight (sigmoid of distance from launch)", "")
def deviation_weight(df, ctx):
    return deviation_weight_at(df["launch_distance_nm"])


# 7. DYNAMIC heading: recomputed at every fix as the ideal bearing from where the aircraft is NOW to its
#    final point. Blank within DEV_MIN_DIST_NM of the final point, where the bearing is just noise.
@fix_metric("dynamic_heading_deg", "Dynamic heading (ideal bearing to final point)", "deg")
def dynamic_heading(df, ctx):
    _, _, lat2, lon2 = _flight_ends(df)
    goal = _bearing_deg(df["lat"], df["lon"], lat2, lon2)
    dist = _haversine_nm(df["lat"].to_numpy(), df["lon"].to_numpy(), lat2.to_numpy(), lon2.to_numpy())
    return goal.where(dist >= DEV_MIN_DIST_NM)


# Current heading minus dynamic heading, signed, -180..+180 (positive = the goal is to the right).
@fix_metric("dynamic_diff_deg", "Dynamic heading difference (goal - current)", "deg")
def dynamic_diff(df, ctx):
    return _wrap180(df["dynamic_heading_deg"] - df["track_deg"])


# The flight's absolute maximum dynamic difference, added to every fix of that flight.
@fix_metric("dynamic_max_abs_diff_deg", "Absolute max dynamic difference (flight)", "deg")
def dynamic_max_abs_diff(df, ctx):
    return _flight_max(df, df["dynamic_diff_deg"].abs())


# Deviation 1 at each fix = weight x |dynamic difference|; then its maximum and average over the flight
# (airborne fixes), each copied onto every fix of the flight.
@fix_metric("deviation_1_deg", "Deviation 1 (weighted |dynamic difference|)", "deg")
def deviation_1_metric(df, ctx):
    return df["deviation_weight"] * df["dynamic_diff_deg"].abs()


@fix_metric("deviation_1_max_deg", "Deviation 1, flight maximum", "deg")
def deviation_1_max(df, ctx):
    return _flight_max(df, df["deviation_1_deg"])


@fix_metric("deviation_1_mean_deg", "Deviation 1, flight average", "deg")
def deviation_1_mean(df, ctx):
    return _flight_mean(df, df["deviation_1_deg"])


# 8. STATIC heading: one fixed bearing for the whole flight, from the launch point (first fix) to the
#    final point (last fix). Same steps as above, labelled static.
@fix_metric("static_heading_deg", "Static heading (launch point to final point)", "deg")
def static_heading(df, ctx):
    lat1, lon1, lat2, lon2 = _flight_ends(df)
    goal = _bearing_deg(lat1, lon1, lat2, lon2)
    span = _haversine_nm(lat1.to_numpy(), lon1.to_numpy(), lat2.to_numpy(), lon2.to_numpy())
    return goal.where(span >= DEV_MIN_DIST_NM)


@fix_metric("static_diff_deg", "Static heading difference (goal - current)", "deg")
def static_diff(df, ctx):
    return _wrap180(df["static_heading_deg"] - df["track_deg"])


@fix_metric("static_max_abs_diff_deg", "Absolute max static difference (flight)", "deg")
def static_max_abs_diff(df, ctx):
    return _flight_max(df, df["static_diff_deg"].abs())


@fix_metric("deviation_2_deg", "Deviation 2 (weighted |static difference|)", "deg")
def deviation_2_metric(df, ctx):
    return df["deviation_weight"] * df["static_diff_deg"].abs()


@fix_metric("deviation_2_max_deg", "Deviation 2, flight maximum", "deg")
def deviation_2_max(df, ctx):
    return _flight_max(df, df["deviation_2_deg"])


@fix_metric("deviation_2_mean_deg", "Deviation 2, flight average", "deg")
def deviation_2_mean(df, ctx):
    return _flight_mean(df, df["deviation_2_deg"])


# --- Per-flight features -------------------------------------------------------------------------------
def _flight_value(g, col):
    s = g[col].dropna()
    return float(s.iloc[0]) if len(s) else np.nan


for _n, _lab in ((1, "Deviation 1"), (2, "Deviation 2")):
    def _mk(n, lab):
        @flight_feature(f"deviation_{n}_max_deg", f"{lab}, maximum (weighted)", "deg", digits=1)
        def _max(g, ctx):
            return _flight_value(g, f"deviation_{n}_max_deg")

        @flight_feature(f"deviation_{n}_mean_deg", f"{lab}, average (weighted)", "deg", digits=1)
        def _mean(g, ctx):
            return _flight_value(g, f"deviation_{n}_mean_deg")
    _mk(_n, _lab)


@flight_feature("mean_abs_dynamic_diff_deg", "Mean |dynamic difference|", "deg", digits=1)
def mean_abs_dynamic_diff(g, ctx):
    s = _airborne_only(g, "dynamic_diff_deg").abs()
    return float(s.mean()) if len(s) else np.nan


@flight_feature("mean_abs_static_diff_deg", "Mean |static difference|", "deg", digits=1)
def mean_abs_static_diff(g, ctx):
    s = _airborne_only(g, "static_diff_deg").abs()
    return float(s.mean()) if len(s) else np.nan


# 180_turns: how many separate times the aircraft was pointed (nearly) away from its final point, i.e. the
# dynamic difference reached TURN_AROUND_DEG or more. A stretch of consecutive fixes counts once.
@flight_feature("180_turns", "180-degree turns (dynamic difference >= TURN_AROUND_DEG)", "", digits=0)
def turns_180(g, ctx):
    d = g["dynamic_diff_deg"].abs().where(~g["on_ground"])
    away = (d >= TURN_AROUND_DEG).fillna(False).astype(bool)
    return int((away & ~away.shift(1, fill_value=False)).sum())


# --- Efficiency -------------------------------------------------------------------------------------------
# efficiency = distance actually flown / shortest (great-circle) distance from the flight's first fix to its last.
# 1.0 = flew perfectly straight; 2.0 = flew twice as far as the direct line; larger = more roundabout.
# Distance flown is computed exactly like the built-in "distance_nm" (sum of the legs between consecutive fixes).
EFFICIENCY_MIN_STRAIGHT_NM = 0.5     # a flight that ends within this of where it began has no meaningful ratio: blank


def _straight_line_nm(g):
    return float(_haversine_nm(g["lat"].iloc[0], g["lon"].iloc[0], g["lat"].iloc[-1], g["lon"].iloc[-1]))


@flight_feature("straight_line_distance_nm", "Shortest distance, start to end", "nm", digits=2)
def straight_line_distance(g, ctx):
    return _straight_line_nm(g)


@flight_feature("efficiency", "Efficiency (distance flown / shortest distance)", "", digits=2)
def efficiency(g, ctx):
    straight = _straight_line_nm(g)
    if len(g) < 2 or not straight >= EFFICIENCY_MIN_STRAIGHT_NM:
        return np.nan
    lat, lon = g["lat"].to_numpy(), g["lon"].to_numpy()
    flown = float(np.nansum(_haversine_nm(lat[:-1], lon[:-1], lat[1:], lon[1:])))
    return flown / straight


# --------------------------------------------------------------------------- #
# Ideas to copy (remove the leading # to try one)
# --------------------------------------------------------------------------- #

# Change the quality thresholds used for the "quality-pass" flag (short airport flights need smaller ones):
# features.QUALITY["min_observations"] = 30
# features.QUALITY["min_duration_min"] = 3

# A per-fix metric that needs an airport (pass --airport KCOS): bearing-independent "distance in miles".
# @fix_metric("dist_airport_mi", "Distance from airport", "mi", needs_airport=True)
# def dist_airport_mi(df, ctx):
#     return df["dist_airport_nm"] * 1.15078

# A per-flight feature: how high above the field the flight got.
# @flight_feature("max_agl_ft_example", "Max height above field", "ft", digits=0, needs_airport=True)
# def max_agl(g, ctx):
#     return g["agl_ft"].max()

# A per-flight feature: total altitude climbed (sum of every positive altitude change).
# @flight_feature("total_climb_ft", "Total altitude climbed", "ft", digits=0)
# def total_climb(g, ctx):
#     d = g["altitude_ft"].diff()
#     return d[d > 0].sum()

# A scatter of two features for all flights, labelled by callsign:
# @custom_plot("duration_vs_distance", scope="all", description="Duration against distance, labelled")
# def duration_vs_distance(table, ctx):
#     import matplotlib.pyplot as plt
#     plt.figure(figsize=(8, 6))
#     plt.scatter(table["duration_min"], table["distance_nm"])
#     for fid, row in table.iterrows():
#         plt.annotate(row["callsign"] or fid, (row["duration_min"], row["distance_nm"]), fontsize=7)
#     plt.xlabel("Duration (min)")
#     plt.ylabel("Distance (nm)")


# --------------------------------------------------------------------------- #
# GMM (unsupervised) and QDA (supervised) trained on a LIST of features, drawn as a 2-D slice
#   python adsb_playback.py plot data/globe/2026-10-08/KCOS --airport KCOS --plot gmm_qda_boundaries --save b.png
#   add  --x FEATURE --y FEATURE  to draw the plane through those two features instead of the PCA plane
# --------------------------------------------------------------------------- #
MODEL_FEATURES = [                     # <- edit this list: any per-flight feature names (see `plot --list`)
    "max_turn_rate_speed_deg_s",
    "mean_vertical_turn_rate_fpm",
    "deviation_1_max_deg",
    "deviation_1_mean_deg",
    "deviation_2_max_deg",
    "deviation_2_mean_deg",
    "airborne_mean_vertical_rate_fpm",
    "airborne_speed_std_kt",
]
GMM_COMPONENTS = 3          # number of clusters the GMM looks for
MIN_PER_CLASS = 5           # QDA needs several flights per class (more than the number of features, or regularise)
QDA_REG = 0.1               # 0 = pure QDA; regularisation keeps it stable when classes are small
IMPUTE_MISSING = True       # blank feature values (e.g. vertical turn rate on a flight that never turned) are
                            # filled with that feature's median; False drops any flight with a blank instead


# Aircraft classes: ICAO type codes grouped by how the aircraft fly. Predicting the exact type (29+ classes, a
# C172 and an SR20 fly almost alike) is a much harder target; these six groups are what the supervised models learn
# and what the clustering page colours by. Add a code to a set to move it; a code in no set becomes "other".
AIRCRAFT_GROUPS = {
    "glider": {"DG1T", "GLID", "DG80", "DG50", "DG40", "AS21", "AS32", "DUOD", "JANU", "LS8", "SGS2", "S10S"},
    "helicopter": {"AS50", "A119", "H60", "R44", "R22", "R66", "EC35", "EC45", "EC30", "EC55", "B407", "B06", "B429",
                   "A109", "A139", "H47", "UH1", "UH1Y", "S76", "AS65", "H500"},
    "piston": {"C172", "DA62", "PA25", "BE65", "PTS2", "EVOT", "COL4", "SR20", "SR22", "S22T", "PA18", "PA46", "P28A", "P28B", "P28R", "PIAT", "DA40", "DA20",
               "DA42", "C182", "C82S", "C82R", "C150", "C152", "C162", "C170", "C177", "C180", "C185", "C206",
               "T206", "C210", "T210", "P210", "C72R", "RV6", "RV7", "RV8", "RV9", "RV10", "RV12", "BE33", "BE35",
               "BE36", "BE55", "BE58", "B58T", "BE76", "BE95", "C421", "C310", "C340", "M20P", "M20J", "M20T",
               "BL8", "CH7A", "P32R", "PA32", "PA34", "PA44", "PA24", "PA22", "J3", "HUSK", "M7", "AA5", "AP22",
               "AP32", "NG5", "LNC2", "LNC4", "GLAS", "CRER", "AEST", "AC11", "BE23", "BE24", "GA8"},
    "turboprop": {"P46T", "SW3", "E120", "C441", "P180", "D328", "PC12", "PC6T", "DHC6", "BE9L", "BE9T", "BE20", "BE30", "B350", "BE10", "BE99", "M600",
                  "M700", "PAY2", "PAY3", "EPIC", "TBM7", "TBM8", "TBM9", "C208", "KODI", "SW4", "DH8A", "DH8B",
                  "DH8C", "DH8D", "AT72", "AT76", "C30J", "C130", "B190"},
    "business_jet": {"C25A", "GALX", "FA50", "C25B", "C25C", "C25M", "C510", "C525", "C550", "C560", "C56X", "C680", "C68A",
                     "C700", "C750", "E50P", "E55P", "E545", "E550", "EA50", "F2TH", "F900", "FA7X", "FA8X", "LJ35",
                     "LJ45", "LJ60", "LJ75", "G280", "GLF4", "GLF5", "GLF6", "GLEX", "GL5T", "GL7T", "CL30", "CL35",
                     "CL60", "H25B", "HDJT", "PC24", "SF50", "PRM1", "BE40"},
    "airliner_heavy": {"CRJ2", "A35K", "A306", "J328", "E135", "E145", "A359", "BCS1", "BCS3", "CRJ7", "CRJ9", "E170", "E75L", "E75S", "E190", "E195", "B737", "B738", "B739",
                       "B38M", "B39M", "B752", "B753", "B763", "B772", "B789", "A319", "A320", "A321", "A20N",
                       "A21N", "MD11", "B744", "C17", "C5M", "K35R", "KC46", "E3TF"},
}
_CLASS_OF_TYPE = {t: cls for cls, types in AIRCRAFT_GROUPS.items() for t in types}


def aircraft_class(row):
    """The label the supervised models learn: the group of the flight's ICAO type code (see AIRCRAFT_GROUPS).
    Return row["type"] here instead to go back to one class per exact type."""
    t = row.get("type") if hasattr(row, "get") else row["type"]
    if not isinstance(t, str) or not t.strip():
        return "unknown"
    return _CLASS_OF_TYPE.get(t.strip().upper(), "other")


@custom_plot("gmm_qda_boundaries", scope="all",
             description="GMM + QDA fitted on MODEL_FEATURES; drawn on the PCA plane, or on --x/--y")
def gmm_qda_boundaries(table, ctx):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    from sklearn.metrics import adjusted_rand_score
    from sklearn.mixture import GaussianMixture
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats = [f for f in MODEL_FEATURES if f in table.columns]
    skipped = [f for f in MODEL_FEATURES if f not in table.columns]
    if skipped:
        print(f"  not in the feature table (needs --airport, or misspelt?): {skipped}")
    xk = ctx.options.get("x") or feats[0]       # only used for the plane when both --x and --y are given
    yk = ctx.options.get("y") or feats[1]
    for ax_name in (xk, yk):
        if ax_name not in feats:
            feats.append(ax_name)          # an axis you asked for is always part of the model
    if len(feats) < 2:
        raise SystemExit("MODEL_FEATURES needs at least 2 usable features")

    d = table[feats].replace([np.inf, -np.inf], np.nan)
    if ctx.options.get("x") and ctx.options.get("y"):
        d = d.dropna(subset=[xk, yk])                  # the two plotted axes must be real values
    d = d.copy()
    blanks = d.isna().sum()
    if IMPUTE_MISSING:
        if blanks.any():
            print("  filled blanks with the median: " + ", ".join(f"{f} ({n})" for f, n in blanks[blanks > 0].items()))
        d = d.fillna(d.median())
        d = d.dropna()                                  # a feature that is blank for every flight
    else:
        d = d.dropna()
    print(f"  using {len(d)} of {len(table)} flights, {len(feats)} features")
    d["label"] = [aircraft_class(table.loc[i]) for i in d.index]
    d = d[d["label"].map(d["label"].value_counts()) >= MIN_PER_CLASS]
    if len(d) < 2 * GMM_COMPONENTS or d["label"].nunique() < 2:
        raise SystemExit(f"not enough labelled flights (have {len(d)}; classes need >= {MIN_PER_CLASS} flights). "
                         "Drop a sparse feature from MODEL_FEATURES, or lower MIN_PER_CLASS.")

    sc = StandardScaler().fit(d[feats].to_numpy())
    X = sc.transform(d[feats].to_numpy())             # models are fitted on standardised features
    classes = sorted(d["label"].unique())
    y = d["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()

    gmm = GaussianMixture(GMM_COMPONENTS, covariance_type="full", n_init=5, random_state=0).fit(X)
    qda = QuadraticDiscriminantAnalysis(reg_param=QDA_REG).fit(X, y)
    comp = gmm.predict(X)

    # Honest accuracy: cross-validated predictions (the scaler is refitted inside each fold).
    folds = min(5, int(np.bincount(y).min()))
    cv_pred = cross_val_predict(make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=QDA_REG)),
                                d[feats].to_numpy(), y, cv=StratifiedKFold(folds, shuffle=True, random_state=0))
    cv_acc = float((cv_pred == y).mean())

    # Drawing a model fitted on many features needs a 2-D plane through feature space. Two choices:
    #   --x and --y given: vary those two features, hold every other feature at its median
    #   otherwise: the plane of the first two principal components (passes through the bulk of the data)
    # Either way, each pixel is expanded back to a full feature vector and classified by the real models.
    if ctx.options.get("x") and ctx.options.get("y"):
        ix, iy = feats.index(xk), feats.index(yk)
        W = np.zeros((len(feats), 2)); W[ix, 0] = W[iy, 1] = 1.0
        base = np.median(X, axis=0); base[[ix, iy]] = 0.0
        s2, c2 = sc.scale_[[ix, iy]], sc.mean_[[ix, iy]]            # show the axes in original units
        xlab, ylab = xk, yk
        note = "held at median: " + (", ".join(f for f in feats if f not in (xk, yk)) or "(none)")
    else:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2).fit(X)
        W, base = pca.components_.T, np.zeros(len(feats))
        s2, c2 = np.ones(2), np.zeros(2)
        xlab, ylab = f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)", f"PC2 ({pca.explained_variance_ratio_[1]:.0%})"
        note = "PCA plane of the standardised features: " + ", ".join(feats)
    P = (X @ W) * s2 + c2                                            # flights in plot coordinates
    pad = lambda v: (v.min() - 0.1 * np.ptp(v) - 1e-9, v.max() + 0.1 * np.ptp(v) + 1e-9)
    (x0, x1), (y0, y1) = pad(P[:, 0]), pad(P[:, 1])
    gx, gy = np.meshgrid(np.linspace(x0, x1, 400), np.linspace(y0, y1, 400))
    z = (np.c_[gx.ravel(), gy.ravel()] - c2) / s2
    grid = base + z @ W.T                                            # back to the full standardised space

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
    cmap_pts = plt.get_cmap("tab10")

    ax = axes[0]                                      # GMM regions + 2-sigma ellipses (marginals in this plane)
    zg = gmm.predict(grid).reshape(gx.shape)
    ax.contourf(gx, gy, zg, levels=np.arange(GMM_COMPONENTS + 1) - 0.5,
                colors=[cmap_pts(k) for k in range(GMM_COMPONENTS)], alpha=0.18)
    ax.contour(gx, gy, zg, levels=np.arange(GMM_COMPONENTS) + 0.5, colors="k", linewidths=1)
    for k in range(GMM_COMPONENTS):
        cov = (W.T @ gmm.covariances_[k] @ W) * np.outer(s2, s2)
        w, v = np.linalg.eigh(cov)
        mu = (gmm.means_[k] @ W) * s2 + c2
        ax.add_patch(Ellipse(mu, 4 * np.sqrt(w[1]), 4 * np.sqrt(w[0]),
                             angle=np.degrees(np.arctan2(v[1, 1], v[0, 1])), fill=False, ec=cmap_pts(k), lw=2))
        m = comp == k
        ax.scatter(P[m, 0], P[m, 1], s=22, color=cmap_pts(k), edgecolor="k", lw=0.3, label=f"cluster {k}")
    ax.set_title(f"GMM, {GMM_COMPONENTS} clusters on {len(feats)} features (unsupervised)\nBIC = {gmm.bic(X):.0f}")

    ax = axes[1]                                      # QDA class regions
    zq = qda.predict(grid).reshape(gx.shape)
    ax.contourf(gx, gy, zq, levels=np.arange(len(classes) + 1) - 0.5,
                colors=[cmap_pts(k) for k in range(len(classes))], alpha=0.18)
    ax.contour(gx, gy, zq, levels=np.arange(len(classes) - 1) + 0.5, colors="k", linewidths=1)
    for k, c in enumerate(classes):
        m = y == k
        ax.scatter(P[m, 0], P[m, 1], s=22, color=cmap_pts(k), edgecolor="k", lw=0.3, label=f"{c} (n={m.sum()})")
    ax.set_title(f"QDA on {len(feats)} features, {len(classes)} classes (supervised)\n"
                 f"train acc {(qda.predict(X) == y).mean():.2f}, cross-validated acc {cv_acc:.2f}")

    fig.suptitle(note, fontsize=8)
    for ax in axes:
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.set_xlabel(xlab); ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="best")
    axes[0].set_ylabel(ylab)
    fig.tight_layout()

    print(f"adjusted Rand index, GMM clusters vs labels: {adjusted_rand_score(y, comp):.2f}")
    print(pd.crosstab(d["label"], comp, rownames=["label"], colnames=["GMM cluster"]))
    print("QDA cross-validated confusion matrix (rows = true, columns = predicted):")
    print(pd.crosstab(pd.Series(np.array(classes)[y], name="true"), pd.Series(np.array(classes)[cv_pred], name="pred")))


# --------------------------------------------------------------------------- #
# THE FEATURE LIST: only these per-flight features are kept (dashboard, CSVs, clustering page).
# To add one back, put its name here (see `plot --list`, or the @flight_feature names in this file and
# features.py). To drop one, delete its line. Set SELECTED_FEATURES = None to keep every feature.
# The per-fix calculations they need (dynamic heading, weights, turn rates, ...) are always computed.
# --------------------------------------------------------------------------- #
SELECTED_FEATURES = [
    "180_turns",                       # 180 degree turns
    "max_altitude_ft",                 # Max altitude
    "turn_altitude_change_ft",         # Altitude change during turns
    "max_abs_acceleration_kt_s",       # Max acceleration
    "mean_abs_acceleration_kt_s",      # Average acceleration
    "deviation_1_max_deg",             # Dynamic deviation (weighted), maximum
    "deviation_1_mean_deg",            # Dynamic deviation (weighted), average
    "max_turn_rate_speed_deg_s",       # Turn rate speed
    "mean_speed_kt",                   # Average ground speed
    "mean_abs_vertical_rate_fpm",      # Average vertical (climb) rate
    "max_abs_vertical_rate_fpm",       # Max vertical (climb) rate
    "efficiency",                      # distance flown / shortest start-to-end distance
]

# Names shown in the dashboard and on the clustering page.
_NAMES = {
    "180_turns": "180 Degree Turns",
    "max_altitude_ft": "Max Altitude",
    "turn_altitude_change_ft": "Altitude Change during Turn",
    "max_abs_acceleration_kt_s": "Max Acceleration",
    "mean_abs_acceleration_kt_s": "Average Acceleration",
    "deviation_1_max_deg": "Dynamic Deviation (weighted), max",
    "deviation_1_mean_deg": "Dynamic Deviation (weighted), average",
    "max_turn_rate_speed_deg_s": "Turn Rate Speed",
    "mean_speed_kt": "Average Ground Speed",
    "mean_abs_vertical_rate_fpm": "Average Vertical Climb Rate",
    "max_abs_vertical_rate_fpm": "Max Vertical Climb Rate",
    "efficiency": "Efficiency",
}
for _k, _v in _NAMES.items():
    if _k in features.FLIGHT_FEATURES:
        features.FLIGHT_FEATURES[_k]["label"] = _v

if SELECTED_FEATURES is not None:
    features.FEATURE_ALLOWLIST = list(SELECTED_FEATURES)
    MODEL_FEATURES = list(SELECTED_FEATURES)                                   # the matplotlib GMM/QDA plot
    features.DEFAULT_CLUSTER_FEATURES = ["max_turn_rate_speed_deg_s", "mean_abs_vertical_rate_fpm"]   # analyze --cluster
