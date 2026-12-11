"""Stratified 5-fold cross-validated accuracy for the seven models on the clustering page.

    python3 cv_eval.py                        # all_summary.csv, all SELECTED_FEATURES together + every pair
    python3 cv_eval.py my_summary.csv --k 3   # another summary CSV / number of GMM & K-Means clusters

Labels come from aircraft_class() in my_features.py (recomputed, so edits there apply at once); classes with fewer than
5 flights (and flights with no type code) are dropped, so every class appears in every fold.
Model settings match clusters.py. Every step (median fill, scaling, fitting) is learned on the 4 training folds only.

Supervised models (QDA, SVM, Gradient Boosting) predict the class directly.
Unsupervised models don't know the labels, so to score them each cluster is given the most common class of the
training flights in it, and a test flight gets the class of the cluster it falls in ("cluster-then-label"):
  GMM / K-Means  predict() on the test flight
  DBSCAN         nearest training core point if within eps, otherwise noise (noise gets its own majority class)
  Isolation Forest only says inlier/outlier, so it can't name an aircraft type: it is not scored.
"""
from __future__ import annotations

import argparse
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import DBSCAN, KMeans
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
MIN_PER_CLASS = 5
# the departures data built with fetch_day.py; the older flights_summary.csv measured flights differently
DEFAULT_DATA = HERE / "all_summary.csv" if (HERE / "all_summary.csv").exists() else HERE / "flights_summary.csv"


class ClusterThenLabel(BaseEstimator, ClassifierMixin):
    """Fit a clusterer without labels, then name each cluster after its most common training class."""

    def __init__(self, clusterer=None, eps: float = 0.5):
        self.clusterer = clusterer
        self.eps = eps

    def fit(self, X, y):
        y = np.asarray(y)
        self.fallback_ = pd.Series(y).mode()[0]
        if isinstance(self.clusterer, DBSCAN):
            self.model_ = clone(self.clusterer).fit(X)
            ids = self.model_.labels_
            core = self.model_.core_sample_indices_
            self.core_X_, self.core_ids_ = X[core], ids[core]
            self.nn_ = NearestNeighbors(n_neighbors=1).fit(self.core_X_) if len(core) else None
        else:
            self.model_ = clone(self.clusterer).fit(X)
            ids = self.model_.predict(X)
        self.map_ = pd.Series(y).groupby(ids).agg(lambda s: s.mode()[0]).to_dict()
        self.classes_ = np.unique(y)
        return self

    def _ids(self, X):
        if isinstance(self.clusterer, DBSCAN):
            if self.nn_ is None:
                return np.full(len(X), -1)
            d, i = self.nn_.kneighbors(X)
            return np.where(d[:, 0] <= self.eps, self.core_ids_[i[:, 0]], -1)
        return self.model_.predict(X)

    def predict(self, X):
        return np.array([self.map_.get(c, self.fallback_) for c in self._ids(X)])


class RobustQDA(BaseEstimator, ClassifierMixin):
    """The page's QDA (reg_param=0.1). Newer scikit-learn refuses it when a class has no more flights than there
    are features (e.g. 5 flights, 12 features); then a shrinkage-regularised QDA (solver='eigen') is used instead."""

    def __init__(self, reg_param: float = 0.1):
        self.reg_param = reg_param

    def fit(self, X, y):
        try:
            self.model_ = QuadraticDiscriminantAnalysis(reg_param=self.reg_param).fit(X, y)
            self.fallback_used_ = False
        except np.linalg.LinAlgError:
            self.model_ = QuadraticDiscriminantAnalysis(solver="eigen", shrinkage=self.reg_param).fit(X, y)
            self.fallback_used_ = True
        RobustQDA.fallbacks += self.fallback_used_
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)


RobustQDA.fallbacks = 0


class Majority(BaseEstimator, ClassifierMixin):
    """Baseline: always predict the most common training class."""

    def fit(self, X, y):
        self.c_ = pd.Series(y).mode()[0]
        return self

    def predict(self, X):
        return np.full(len(X), self.c_)


def models(k: int, n_classes: int, eps: float, min_samples: int) -> dict:
    """Same settings as clusters.py."""
    return {
        "QDA": RobustQDA(0.1),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, gamma="scale"),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=0),
        f"GMM (k={k})": ClusterThenLabel(GaussianMixture(k, covariance_type="full", n_init=2, reg_covar=1e-4,
                                                         random_state=0)),
        f"K-Means (k={k})": ClusterThenLabel(KMeans(k, n_init=5, random_state=0)),
        f"GMM (k={n_classes})": ClusterThenLabel(GaussianMixture(n_classes, covariance_type="full", n_init=2,
                                                                 reg_covar=1e-4, random_state=0)),
        f"K-Means (k={n_classes})": ClusterThenLabel(KMeans(n_classes, n_init=5, random_state=0)),
        "DBSCAN": ClusterThenLabel(DBSCAN(eps=eps, min_samples=min_samples), eps=eps),
        "Majority-class baseline": Majority(),
    }


def cross_validate(est, X, y, folds: int = 5, seed: int = 0):
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    acc, bal = [], []
    for tr, te in cv.split(X, y):
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clone(est))
        pred = pipe.fit(X[tr], y[tr]).predict(X[te])
        acc.append(accuracy_score(y[te], pred))
        bal.append(balanced_accuracy_score(y[te], pred))
    return np.mean(acc), np.std(acc), np.mean(bal)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", default=str(DEFAULT_DATA))
    ap.add_argument("--k", type=int, default=3, help="clusters for GMM / K-Means (page default 3)")
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--min-samples", type=int, default=5)
    ap.add_argument("--no-pairs", action="store_true", help="skip the per-feature-pair table (faster)")
    ap.add_argument("--out", help="also save the results to this CSV")
    a = ap.parse_args()

    import my_features
    df = pd.read_csv(a.csv)
    feats = [f for f in (my_features.SELECTED_FEATURES or []) if f in df.columns] or \
        [c for c in df.select_dtypes("number").columns if c not in ("start_time",)]
    labels = pd.Series([str(my_features.aircraft_class(r)) for _, r in df.iterrows()])   # current definition
    counts = labels.value_counts()
    keep = (labels.map(counts) >= MIN_PER_CLASS) & (labels != "unknown")     # "unknown" = no type code, not a class
    df, y = df[keep].reset_index(drop=True), labels[keep].to_numpy()
    X = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy()
    n_classes = len(np.unique(y))
    print(f"{len(y)} flights, {n_classes} classes with {MIN_PER_CLASS}+ flights "
          f"({int((~keep).sum())} flights dropped: no type code, or a class with under {MIN_PER_CLASS}), {len(feats)} features\n")

    ms = models(a.k, n_classes, a.eps, a.min_samples)
    rows = []
    warnings.simplefilter("ignore")
    print(f"ALL {len(feats)} FEATURES TOGETHER  (stratified 5-fold, mean ± sd over folds)")
    print(f"{'model':26s}{'accuracy':>16s}{'balanced acc':>14s}")
    for name, est in ms.items():
        RobustQDA.fallbacks = 0
        m, s, b = cross_validate(est, X, y)
        if name == "QDA" and RobustQDA.fallbacks:
            name = "QDA (shrinkage)*"
        rows.append({"features": "all", "model": name, "accuracy": m, "accuracy_sd": s, "balanced_accuracy": b})
        print(f"{name:26s}{m:>9.1%} ± {s:4.1%}{b:>13.1%}")
    print(f"{'Isolation Forest':26s}{'n/a (outlier detector, names no class)':>40s}")
    if any(r["model"] == "QDA (shrinkage)*" for r in rows):
        print("* some classes have fewer flights than features, so QDA used solver='eigen', shrinkage=0.1")

    if not a.no_pairs:
        pair_rows = []
        pairs = list(combinations(range(len(feats)), 2))
        print(f"\nEACH OF THE {len(pairs)} FEATURE PAIRS ON THE PAGE  (accuracy across pairs)")
        for name, est in ms.items():
            accs = []
            for i, j in pairs:
                m, s, b = cross_validate(est, X[:, [i, j]], y)
                accs.append(m)
                pair_rows.append({"features": f"{feats[i]} + {feats[j]}", "model": name, "accuracy": m,
                                  "accuracy_sd": s, "balanced_accuracy": b})
            best = int(np.argmax(accs))
            i, j = pairs[best]
            print(f"{name:26s} median {np.median(accs):6.1%}   best {accs[best]:6.1%}  ({feats[i]} + {feats[j]})")
        rows += pair_rows

    if a.out:
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
