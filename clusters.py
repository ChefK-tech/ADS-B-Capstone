"""Build the interactive model page: seven models for ANY pair of features, as one self-contained HTML
file that works offline.

The dots can be FLIGHTS (one summary point per flight) or POINTS (every position fix is a dot); see summary.py.

    unsupervised   GMM, K-Means, DBSCAN, Isolation Forest (outliers)
    supervised     QDA, SVM, Gradient Boosting          (learn the labels returned by aircraft_class())

Every pair of features is fitted here in Python (seconds to minutes). GMM, QDA and K-Means go into the page as
a few parameters; SVM, Gradient Boosting and Isolation Forest have no compact formula, so each is stored as a
coarse grid of its decisions over the plane; DBSCAN has no boundary at all, so only its point labels are stored.
The page then draws everything from that, so choosing a different X or Y feature is instant.
"""
from __future__ import annotations

import html as _html
import json
import math
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import features as F
import summary as S

TEMPLATE = Path(__file__).with_name("cluster_template.html")
MIN_FLIGHTS = 10            # a pair needs at least this many flights that have both features
ALL_MODELS = ("gmm", "qda", "kmeans", "dbscan", "iforest", "svm", "gboost")
GRID_BUDGET = 3_000_000     # total characters allowed for the stored decision grids across all pairs
GRID_MAX, GRID_MIN = 14000, 900


def require_sklearn() -> None:
    """Fail early, with the fix, if scikit-learn is missing (the models can't be fitted without it)."""
    try:
        import sklearn  # noqa: F401
    except ImportError:
        raise SystemExit("The clustering page needs scikit-learn. Install it with:\n"
                         "    python -m pip install -r requirements-analysis.txt\n"
                         "(use the same Python you run adsb_playback.py with), then run the command again.")


def _num(v, nd=4):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def _cov_row(cov, sd):
    """[sxx, sxy, syy] of a 2x2 covariance fitted on standardised data, back in the feature's own units."""
    return [float(cov[0, 0] * sd[0] ** 2), float(cov[0, 1] * sd[0] * sd[1]), float(cov[1, 1] * sd[1] ** 2)]


def _bounds(xy: np.ndarray) -> list[float]:
    """The plotted range: the data range plus 8% on each side (the page uses the same numbers)."""
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = np.where(hi - lo > 0, hi - lo, 1.0) * 0.08
    return [float(lo[0] - pad[0]), float(hi[0] + pad[0]), float(lo[1] - pad[1]), float(hi[1] + pad[1])]


def _grid_shape(n_pairs: int) -> tuple[int, int]:
    cells = int(min(GRID_MAX, max(GRID_MIN, GRID_BUDGET // max(1, 3 * n_pairs))))
    gx = int(math.sqrt(cells * 1.4))
    return gx, max(8, cells // gx)


def _encode(ids: np.ndarray) -> str:
    """One character per cell: chr(48 + id), ids 0..43 (stays clear of quotes and backslashes)."""
    return "".join(chr(48 + int(i)) for i in ids)


def fit_pair(xy: np.ndarray, labels: np.ndarray, classes: list[str], k: int = 3, min_per_class: int = 5,
             reg: float = 0.1, models=ALL_MODELS, grid=(100, 70), eps: float = 0.5, min_samples: int = 5,
             outlier_fraction: float = 0.05, groups: np.ndarray | None = None):
    """Fit the chosen models on two features. `groups` (the flight of every row) is given when rows are
    position fixes rather than flights: classes are then counted in flights and cross-validation keeps each
    flight's fixes together, so the accuracy isn't inflated by testing on fixes of a flight it trained on. Parameters are returned in the features' original units.
    None if the pair can't be fitted at all. A model that fails on a pair is simply left out."""
    from sklearn.cluster import DBSCAN, KMeans
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
    from sklearn.metrics import adjusted_rand_score
    from sklearn.mixture import GaussianMixture
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    n = len(xy)
    mu, sd = xy.mean(axis=0), xy.std(axis=0)
    if n < max(MIN_FLIGHTS, 3 * k) or (sd < 1e-9).any():
        return None
    Z = (xy - mu) / sd
    out = {"n": int(n)}
    gx, gy = grid
    b = _bounds(xy)
    out["b"], out["gs"] = [round(v, 6) for v in b], [gx, gy]
    centers = np.c_[np.tile(b[0] + (np.arange(gx) + .5) / gx * (b[1] - b[0]), gy),
                    np.repeat(b[3] - (np.arange(gy) + .5) / gy * (b[3] - b[2]), gx)]   # row-major, top row first
    G = (centers - mu) / sd                                                            # the grid in standardised units

    counts = (pd.Series(groups).groupby(labels).nunique() if groups is not None else pd.Series(labels).value_counts())
    kept = [c for c in classes if counts.get(c, 0) >= min_per_class]
    keep = np.isin(labels, kept)
    cls = {c: i for i, c in enumerate(kept)}
    yk = np.array([cls[v] for v in labels[keep]]) if len(kept) >= 2 else None
    comp_gmm = comp_km = None

    def agree(pred):
        return float(adjusted_rand_score(yk, pred[keep])) if yk is not None else None

    def cv_accuracy(est):
        try:
            if groups is None:
                folds = min(5, int(np.bincount(yk).min()))
                if folds < 2:
                    return None
                cv, kw = StratifiedKFold(folds, shuffle=True, random_state=0), {}
            else:
                gk = groups[keep]
                folds = min(5, int(pd.Series(gk).groupby(yk).nunique().min()))
                if folds < 2:
                    return None
                cv, kw = StratifiedGroupKFold(folds, shuffle=True, random_state=0), {"groups": gk}
            pred = cross_val_predict(make_pipeline(StandardScaler(), est), xy[keep], yk, cv=cv, **kw)
            return float((pred == yk).mean())
        except Exception:                      # a fold that loses a class etc.: no cross-validated figure
            return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "gmm" in models:
            gmm = GaussianMixture(k, covariance_type="full", n_init=2, reg_covar=1e-4, random_state=0).fit(Z)
            order = np.argsort(-gmm.weights_)                              # biggest cluster first = stable colours
            out["g"] = [[float(gmm.weights_[c]), *map(float, gmm.means_[c] * sd + mu), *_cov_row(gmm.covariances_[c], sd)]
                        for c in order]
            comp_gmm = np.argsort(order)[gmm.predict(Z)]
            if yk is not None:
                out["ari"] = agree(comp_gmm)

        if "qda" in models and yk is not None:
            qda = QuadraticDiscriminantAnalysis(reg_param=reg, store_covariance=True).fit(Z[keep], yk)
            out["q"] = [[classes.index(kept[i]), float(qda.priors_[i]), *map(float, qda.means_[i] * sd + mu),
                         *_cov_row(qda.covariance_[i], sd)] for i in range(len(kept))]
            out["acc"] = float((qda.predict(Z[keep]) == yk).mean())
            cv = cv_accuracy(QuadraticDiscriminantAnalysis(reg_param=reg))
            if cv is not None:
                out["cv"] = cv

        if "kmeans" in models:
            km = KMeans(k, n_init=5, random_state=0).fit(Z)
            order = np.argsort(-np.bincount(km.labels_, minlength=k))
            comp_km = np.argsort(order)[km.labels_]
            out["km"] = {"c": [[float(v) for v in km.cluster_centers_[c] * sd + mu] for c in order],
                         "sd": [float(sd[0]), float(sd[1])], "ari": agree(comp_km)}

        if "dbscan" in models:
            lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)
            out["db"] = {"l": [int(v) for v in lab], "nc": int(lab.max() + 1), "nn": int((lab < 0).sum()),
                         "eps": eps, "ms": min_samples}
            if yk is not None and lab.max() >= 0:
                out["db"]["ari"] = agree(lab)

        if "iforest" in models:
            iso = IsolationForest(n_estimators=100, contamination=outlier_fraction, random_state=0).fit(Z)
            flags = (iso.predict(Z) == -1).astype(int)
            out["if"] = {"f": [int(v) for v in flags], "n": int(flags.sum()), "c": outlier_fraction,
                         "g": _encode((iso.predict(G) == -1).astype(int))}

        if yk is not None and len(kept) <= 40:
            if "svm" in models:
                svm = SVC(kernel="rbf", C=1.0, gamma="scale").fit(Z[keep], yk)
                out["sv"] = {"g": _encode(svm.predict(G)), "acc": float((svm.predict(Z[keep]) == yk).mean()),
                             "cv": cv_accuracy(SVC(kernel="rbf", C=1.0, gamma="scale"))}
            if "gboost" in models:
                make = lambda: GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=0)
                gb = make().fit(Z[keep], yk)
                out["gb"] = {"g": _encode(gb.predict(G)), "acc": float((gb.predict(Z[keep]) == yk).mean()),
                             "cv": cv_accuracy(make())}
    return out


def build_payload(table: pd.DataFrame, label_fn=None, k: int = 3, only: list[str] | None = None,
                  min_per_class: int = 5, reg: float = 0.1, verbose: bool = True, models=ALL_MODELS,
                  eps: float = 0.5, min_samples: int = 5, outlier_fraction: float = 0.05, n_jobs: int = -1,
                  kind: str = "flights", max_points: int = 2000) -> dict:
    """kind="flights": each row of `table` is one flight (the per-flight summary).
    kind="points":  each row is one position fix (needs a flight_id column); at most ~max_points are kept,
                    spread over all flights, because every model is fitted for every pair of features."""
    require_sklearn()
    if kind not in ("flights", "points"):
        raise SystemExit("kind must be 'flights' or 'points'")
    table = table.reset_index() if "flight_id" not in table.columns else table.reset_index(drop=True)
    if kind == "points" and "flight_id" not in table.columns:
        raise SystemExit("clustering on points needs a flight_id column")
    available = S.default_features(table, kind)                    # decided on the full table, before thinning
    if kind == "points":
        n_all = len(table)
        table = S.sample_points(table, max_points)
        if verbose and len(table) < n_all:
            print(f"  using {len(table):,} of {n_all:,} points (--max-cluster-points), spread over every flight", flush=True)
    names = [n for n in (only or available) if n in table.columns]
    num = table[names].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    names = [n for n in names if num[n].notna().sum() >= MIN_FLIGHTS and num[n].std() > 1e-9]
    if len(names) < 2:
        raise SystemExit("need at least two numeric features with enough rows to cluster")
    num = num[names]
    meta = {n: S.feature_meta(n) for n in names}

    # One label per flight (from its first row), then given to every row of that flight.
    first_rows = table.drop_duplicates("flight_id").set_index("flight_id")
    if label_fn is None and "aircraft_class" in first_rows.columns:
        lab_of = first_rows["aircraft_class"].astype(str).to_dict()
    else:
        fn = label_fn or (lambda row: row.get("type") or "unknown")
        lab_of = {fid: str(fn(r)) for fid, r in first_rows.iterrows()}
    labels = table["flight_id"].map(lab_of).astype(str).to_numpy()
    groups = table["flight_id"].astype(str).to_numpy() if kind == "points" else None
    classes = sorted(set(labels))
    pairs = list(combinations(range(len(names)), 2))
    grid = _grid_shape(len(pairs))
    arrays = num.to_numpy()

    def job(i, j):
        ok = ~np.isnan(arrays[:, [i, j]]).any(axis=1)
        if not ok.any():
            return None
        return fit_pair(arrays[ok][:, [i, j]], labels[ok], classes, k, min_per_class, reg, models, grid,
                        eps, min_samples, outlier_fraction, None if groups is None else groups[ok])

    results = None
    if n_jobs != 1 and len(pairs) > 4:
        try:
            from joblib import Parallel, delayed
            if verbose:
                print(f"  fitting {len(pairs)} feature pairs x {len(models)} models (all CPU cores)...", flush=True)
            results = Parallel(n_jobs=n_jobs)(delayed(job)(i, j) for i, j in pairs)
        except Exception as e:                                   # no joblib / can't start workers: run serially
            if verbose:
                print(f"  parallel fitting unavailable ({type(e).__name__}); running one pair at a time", flush=True)
    if results is None:
        results = []
        for n_done, (i, j) in enumerate(pairs, 1):
            results.append(job(i, j))
            if verbose and (n_done % 5 == 0 or n_done == len(pairs)):
                print(f"\r  fitted {n_done}/{len(pairs)} feature pairs", end="", flush=True)
        if verbose:
            print()
    fitted = {f"{i},{j}": m for (i, j), m in zip(pairs, results) if m}
    if verbose:
        print(f"  fitted {len(pairs)} feature pairs ({len(fitted)} with enough flights)")

    def txt(v):
        return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)

    flights = [{"id": str(r.flight_id), "cs": txt(getattr(r, "callsign", "")), "icao": txt(getattr(r, "icao24", "")),
                "type": txt(getattr(r, "type", "")), "label": lab}
               for r, lab in zip(table.itertuples(index=False), labels)]
    return {"k": k, "kind": kind, "unit": "flights" if kind == "flights" else "points", "classes": classes,
            "flights": flights,
            "features": [{"name": n, "label": meta[n]["label"], "unit": meta[n]["unit"],
                          "digits": meta[n]["digits"]} for n in names],
            "x": [[_num(v) for v in row] for row in num.to_numpy()], "models": fitted,
            "shown": [m for m in ALL_MODELS if m in models]}


def build_page(table: pd.DataFrame, out: Path, title: str = "Clustering models", map_link: str = "",
               **kw) -> Path:
    payload = build_payload(table, **kw)
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    page = (TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", data)
            .replace("__TITLE__", _html.escape(title)).replace("__MAP_LINK__", _html.escape(map_link)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
