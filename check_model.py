"""Check whether the aircraft-class models still work on a DIFFERENT dataset.

The models are trained on the reference flights (all_summary.csv by default), then used to predict the
aircraft class of every flight in the new data, and the predictions are compared with the real class
(from each flight's ICAO type code, via aircraft_class() in my_features.py).

    python3 check_model.py new_summary.csv                     # a one-row-per-flight summary CSV
    python3 check_model.py new_combined.csv                    # a combined / fixes CSV (many rows per flight)
    python3 check_model.py data/globe/2026-11-02/KCOS          # raw ADS-B: any file, folder or archive `render` reads
    python3 check_model.py new.csv --models gboost --out preds.csv
    python3 check_model.py --self-test                         # hold out 20% of the reference flights as "new" data

It checks, in order:
  1. features   every feature in SELECTED_FEATURES is present, and how much of each is missing
  2. labels     how many flights have a known class; type codes in no AIRCRAFT_GROUPS group are listed
  3. overlap    flights that are also in the reference data are left out of training (or kept, with
                --keep-overlap, which makes the score look too good)
  4. drift      features whose values look different from the reference flights (KS test)
  5. accuracy   accuracy and balanced accuracy on the new flights, per class, and a confusion matrix,
                compared with (a) guessing the most common class and (b) the cross-validated accuracy on the
                reference data, i.e. what the model is expected to get
and ends with a verdict per model:
  WORKING   beats the baseline by MIN_GAIN and is within MAX_DROP of its cross-validated accuracy
  DEGRADED  beats the baseline by MIN_GAIN, but is more than MAX_DROP below its cross-validated accuracy
  FAILING   does not beat the baseline by MIN_GAIN
The exit code is 0 when every model is WORKING, 1 otherwise (handy in scripts).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import my_features  # noqa: E402  (registers the features and defines aircraft_class / SELECTED_FEATURES)
from cv_eval import DEFAULT_DATA, MIN_PER_CLASS, RobustQDA, cross_validate  # noqa: E402

MIN_GAIN = 0.10     # must beat "always guess the most common class" by at least this much
MAX_DROP = 0.10     # and lose no more than this much compared with its cross-validated accuracy
DRIFT_KS = 0.30     # KS statistic above which a feature's distribution is flagged as different
MISSING_WARN = 0.20


def model_zoo():
    """Same settings as clusters.py / cv_eval.py."""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.svm import SVC
    return {
        "gboost": ("Gradient Boosting", GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=0)),
        "svm": ("SVM (RBF)", SVC(kernel="rbf", C=1.0, gamma="scale")),
        "qda": ("QDA", RobustQDA(0.1)),
    }


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_flights(inputs: list[str], airport: str | None, enrich: bool, split_gap_min: float,
                 min_fixes: int) -> pd.DataFrame:
    """Any supported input -> one row per flight with the per-flight features and the ICAO type."""
    import summary as S
    feats = list(my_features.SELECTED_FEATURES or [])
    if len(inputs) == 1 and Path(inputs[0]).suffix.lower() == ".csv":
        kind, df = S.read_csv(inputs[0])
        if feats and all(f in df.columns for f in feats):          # already has the features computed
            print(f"reading {inputs[0]}: a {'summary' if kind == 'flights' else 'combined/fixes'} CSV "
                  "with the features already computed")
            return df if kind == "flights" else S.flights_from_points(df)
        lacking = [f for f in feats if f not in df.columns]
        print(f"{inputs[0]} lacks {', '.join(lacking[:4])}{' ...' if len(lacking) > 4 else ''}: "
              "computing every feature from its positions instead")

    # Raw ADS-B data: load, (optionally) look up aircraft types, compute the features.
    import features
    import loaders
    import sources
    print("loading the ADS-B positions and computing features...")
    df = pd.concat([loaders.load_path(p) for p in inputs], ignore_index=True)
    df = sources.normalize(df)
    if enrich:
        import reference
        df = reference.enrich_aircraft(df)
    ap = sources.lookup_airport(airport) if airport else None
    _, table = features.compute(df, ap, split_gap_min * 60, min_fixes)
    return S.flights_from_table(table)


def labels_of(df: pd.DataFrame) -> pd.Series:
    """The current aircraft_class() of every flight (recomputed, so edits to AIRCRAFT_GROUPS apply)."""
    types = df["type"] if "type" in df.columns else pd.Series([""] * len(df), index=df.index)
    return pd.Series([str(my_features.aircraft_class({"type": t if isinstance(t, str) else ""})) for t in types],
                     index=df.index)


def matrix(df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return df.reindex(columns=feats).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan) \
        .to_numpy(float)


# --------------------------------------------------------------------------- #
# Report helpers
# --------------------------------------------------------------------------- #
def header(n: int, text: str) -> None:
    print(f"\n{n}. {text}\n" + "-" * (len(text) + 3))


def flight_keys(df: pd.DataFrame) -> pd.Series:
    """One key per flight: aircraft + start minute (flight_id alone is reused across datasets)."""
    if "icao24" in df.columns and "start_time" in df.columns:
        st = (pd.to_numeric(df["start_time"], errors="coerce") // 60).astype("Int64").astype(str)
        return df["icao24"].astype(str).str.lower() + "@" + st
    if "flight_id" in df.columns:
        return df["flight_id"].astype(str)
    return pd.Series([f"row{i}" for i in range(len(df))], index=df.index)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="new data: summary/combined CSV, or raw ADS-B files/folders")
    ap.add_argument("--train", default=str(DEFAULT_DATA), help="reference flights (summary CSV)")
    ap.add_argument("--models", default="gboost,svm,qda", help="any of gboost,svm,qda (default all three)")
    ap.add_argument("--out", help="write every new flight's prediction to this CSV")
    ap.add_argument("--self-test", action="store_true",
                    help="no new data: hold out a stratified 20%% of the reference flights and check on those")
    ap.add_argument("--airport", help="airport code for raw data (needs internet for the airport lookup)")
    ap.add_argument("--no-enrich", action="store_true", help="raw data: skip the online aircraft-type lookup")
    ap.add_argument("--split-gap", type=float, default=30, help="raw data: minutes without a fix that split a flight")
    ap.add_argument("--min-fixes", type=int, default=5, help="raw data: drop flights with fewer fixes")
    ap.add_argument("--keep-overlap", action="store_true",
                    help="keep flights that are also in the new data in the training set (default: left out)")
    ap.add_argument("--min-gain", type=float, default=MIN_GAIN)
    ap.add_argument("--max-drop", type=float, default=MAX_DROP)
    a = ap.parse_args()
    if not a.inputs and not a.self_test:
        ap.error("give the new data to check, or --self-test")

    from scipy.stats import ks_2samp
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    warnings.simplefilter("ignore")

    zoo = model_zoo()
    chosen = [m.strip().lower() for m in a.models.split(",") if m.strip()]
    if bad := [m for m in chosen if m not in zoo]:
        sys.exit(f"unknown model(s) {bad}; choose from {', '.join(zoo)}")
    feats = list(my_features.SELECTED_FEATURES or [])
    if not feats:
        sys.exit("SELECTED_FEATURES in my_features.py is empty / None; list the features the models should use")

    # ---- reference (training) flights
    train = pd.read_csv(a.train, low_memory=False)
    train["_class"] = labels_of(train)
    counts = train["_class"].value_counts()
    train = train[(train["_class"] != "unknown") & (train["_class"].map(counts) >= MIN_PER_CLASS)]
    if a.self_test:
        train, new = train_test_split(train, test_size=0.2, stratify=train["_class"], random_state=0)
        train, new = train.reset_index(drop=True), new.reset_index(drop=True)
        source = f"self-test, 20% held out of {Path(a.train).name}"
    else:
        new = load_flights(a.inputs, a.airport, not a.no_enrich, a.split_gap, a.min_fixes).reset_index(drop=True)
        new["_class"] = labels_of(new)
        source = ", ".join(a.inputs)
    overlap = 0
    if not a.self_test:
        in_new = flight_keys(train).isin(set(flight_keys(new)))
        overlap = int(in_new.sum())
        if overlap and not a.keep_overlap:
            train = train[~in_new.to_numpy()]
            counts = train["_class"].value_counts()
            train = train[train["_class"].map(counts) >= MIN_PER_CLASS]
    classes = sorted(train["_class"].unique())
    Xtr, ytr = matrix(train, feats), train["_class"].to_numpy()

    print("=" * 78)
    print(f"MODEL CHECK   reference: {Path(a.train).name} ({len(train)} flights, {len(classes)} classes)")
    print(f"              new data:  {source} ({len(new)} flights)")
    print("=" * 78)

    # 1. features
    header(1, "Features")
    missing_cols = [f for f in feats if f not in new.columns]
    Xnew = matrix(new, feats)
    if missing_cols:
        print(f"  FAIL  missing in the new data: {', '.join(missing_cols)} (filled with the reference median)")
    miss = np.isnan(Xnew).mean(axis=0) if len(new) else np.zeros(len(feats))
    flagged = [(f, m) for f, m in zip(feats, miss) if m > MISSING_WARN and f not in missing_cols]
    for f, m in flagged:
        print(f"  WARN  {f}: {m:.0%} of flights have no value (filled with the reference median)")
    if not missing_cols and not flagged:
        print(f"  OK    all {len(feats)} features present; at most {miss.max():.0%} missing in any one")

    # 2. labels
    header(2, "Labels (aircraft class from the type code)")
    nc = new["_class"].value_counts()
    print("  " + ", ".join(f"{c} {n}" for c, n in nc.items()))
    others = new.loc[new["_class"] == "other", "type"].value_counts() if "type" in new.columns else pd.Series()
    if len(others):
        print(f"  WARN  {int(others.sum())} flights have type codes in no AIRCRAFT_GROUPS group "
              f"(add them in my_features.py): {', '.join(f'{t} ({n})' for t, n in others.items())}")
    unseen = sorted(set(nc.index) - set(classes) - {"unknown", "other"})
    if unseen:
        print(f"  WARN  classes the models never saw in training: {', '.join(unseen)}")
    scored = new["_class"].isin(classes).to_numpy()
    print(f"  {'OK  ' if scored.sum() else 'FAIL'}  {int(scored.sum())} of {len(new)} flights have a class the "
          "models know, so they can be scored" + ("" if scored.sum() else
          " (no 'type' column / type lookup off: predictions only)"))

    # 3. overlap
    header(3, "Overlap with the reference flights")
    if a.self_test:
        print("  OK    held-out flights are not used for training")
    elif not overlap:
        print("  OK    no flight appears in both")
    elif a.keep_overlap:
        print(f"  WARN  {overlap} new flights are also in {Path(a.train).name} and were kept for training "
              "(--keep-overlap): the model has already seen them, so the accuracy will look too good.")
    else:
        print(f"  NOTE  {overlap} new flights are also in {Path(a.train).name}; they were left out of training, "
              f"which now uses {len(train)} flights, so the test stays fair.")

    # 4. drift
    header(4, "Drift (do the new flights look like the reference flights?)")
    drifted = []
    for i, f in enumerate(feats):
        a_, b_ = Xtr[:, i], Xnew[:, i]
        a_, b_ = a_[~np.isnan(a_)], b_[~np.isnan(b_)]
        if len(a_) >= 5 and len(b_) >= 5:
            d = ks_2samp(a_, b_).statistic
            if d > DRIFT_KS:
                drifted.append(f)
                print(f"  WARN  {f}: KS {d:.2f}  (median {np.median(a_):.4g} -> {np.median(b_):.4g})")
    if not drifted:
        print(f"  OK    no feature differs much (all KS statistics <= {DRIFT_KS})")

    # 5. accuracy
    header(5, "Accuracy on the new flights")
    yn = new["_class"].to_numpy()
    base_cls = pd.Series(yn[scored]).mode()[0] if scored.any() else None
    baseline = float((yn[scored] == base_cls).mean()) if scored.any() else float("nan")
    if scored.any():
        print(f"  baseline: always guessing '{base_cls}' (most common class in the new data) = {baseline:.1%}")
    print(f"  {'model':20s}{'expected (CV)':>14s}{'new data':>10s}{'balanced':>10s}{'vs baseline':>13s}   verdict")
    verdicts, preds = {}, {}
    for key in chosen:
        name, est = zoo[key]
        cv_acc = cross_validate(est, Xtr, ytr)[0]
        pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), est)
        pipe.fit(Xtr, ytr)
        p = pipe.predict(Xnew) if len(new) else np.array([])
        preds[key] = p
        if not scored.any():
            print(f"  {name:20s}{cv_acc:>13.1%}{'—':>10s}{'—':>10s}{'—':>13s}   (no labels to score)")
            continue
        acc = accuracy_score(yn[scored], p[scored])
        bal = balanced_accuracy_score(yn[scored], p[scored])
        if acc - baseline < a.min_gain:
            v = "FAILING"
        elif cv_acc - acc > a.max_drop:
            v = "DEGRADED"
        else:
            v = "WORKING"
        verdicts[name] = v
        print(f"  {name:20s}{cv_acc:>13.1%}{acc:>10.1%}{bal:>10.1%}{acc - baseline:>+12.1%}   {v}")

    if scored.any() and chosen:
        best = max(chosen, key=lambda k: (preds[k][scored] == yn[scored]).mean())
        name = zoo[best][0]
        labs = [c for c in classes if c in set(yn[scored]) | set(preds[best][scored])]
        cm = pd.DataFrame(confusion_matrix(yn[scored], preds[best][scored], labels=labs), index=labs, columns=labs)
        rec = pd.Series(np.diag(cm) / cm.sum(axis=1).replace(0, np.nan), index=labs)
        print(f"\n  {name}, class by class (rows = real class, columns = predicted):")
        w = max(len(c) for c in labs) + 2
        print(" " * (w + 2) + "".join(f"{c[:8]:>9s}" for c in labs) + "   caught")
        for c in labs:
            print(f"  {c:{w}s}" + "".join(f"{v:>9d}" for v in cm.loc[c]) +
                  (f"   {rec[c]:5.0%} of {int(cm.loc[c].sum())}" if cm.loc[c].sum() else "   —"))

    # predictions file
    if a.out:
        cols = [c for c in ("flight_id", "callsign", "icao24", "type") if c in new.columns]
        out = new[cols].copy()
        out["real_class"] = new["_class"]
        for key in chosen:
            out[f"pred_{key}"] = preds[key]
            out[f"correct_{key}"] = np.where(scored, preds[key] == yn, pd.NA)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.out, index=False)
        print(f"\n  wrote {a.out} (one row per new flight, with each model's prediction)")

    # verdict
    print("\n" + "=" * 78)
    if not verdicts:
        print("VERDICT: no flights with a known class, so nothing could be scored (see 2. Labels).")
        return 1
    for name, v in verdicts.items():
        print(f"VERDICT  {name:20s}{v}")
    notes = []
    if overlap and a.keep_overlap:
        notes.append(f"{overlap} flights overlap the training data")
    if drifted:
        notes.append(f"{len(drifted)} feature(s) drifted")
    if missing_cols or flagged:
        notes.append("features missing")
    if notes:
        print("         caution: " + "; ".join(notes) + " (see above)")
    print(f"         (WORKING = beats the baseline by {a.min_gain:.0%}+ and is within {a.max_drop:.0%} of the "
          "cross-validated accuracy)")
    print("=" * 78)
    return 0 if all(v == "WORKING" for v in verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
