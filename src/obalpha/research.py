"""Chronological splits, leakage-safe models, and dependence-aware inference for the grid dataset.

* Splits are chronological over exchange time: 60% train, 20% validation, 20% test. Observations are never shuffled.
* A purge of PURGE_NS (the longest horizon) separates adjacent splits, so no label straddles a boundary. An embargo of
  the same length follows each boundary.
* Normalisation statistics are estimated on training rows only.
* Inference uses a block bootstrap over 5-minute blocks, because adjacent 1-second observations and overlapping
  30-second labels are strongly dependent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

NS = 1_000_000_000
PURGE_NS = 30 * NS
BLOCK_NS = 300 * NS
MIN_BLOCKS = 10  # with fewer blocks the bootstrap cannot represent dependence; intervals are not reported


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def chronological_split(grid: pd.DataFrame, bounds: tuple[int, int] | None = None) -> Split:
    """Index sets for train, validation and test with purge and embargo around each boundary."""
    g = grid[grid.valid].sort_values("t_ns")
    t = g.t_ns.to_numpy(np.int64)
    t0, t1 = (t.min(), t.max()) if bounds is None else bounds
    span = t1 - t0
    b1, b2 = t0 + int(0.6 * span), t0 + int(0.8 * span)
    train = (t >= t0) & (t < b1 - PURGE_NS)
    val = (t >= b1 + PURGE_NS) & (t < b2 - PURGE_NS)
    test = (t >= b2 + PURGE_NS) & (t <= t1)
    if not (train.any() and val.any() and test.any()):
        raise ValueError("A chronological split is empty; the session is too short for the 30 s purge.")
    return Split(train=g.index.to_numpy()[train], val=g.index.to_numpy()[val], test=g.index.to_numpy()[test])


def block_ids(t_ns: np.ndarray) -> np.ndarray:
    return (t_ns - t_ns.min()) // BLOCK_NS if len(t_ns) else np.array([], dtype=np.int64)


def block_bootstrap(stat: Callable[[np.ndarray], float], n_obs: int, blocks: np.ndarray, B: int = 1000,
                    seed: int = 0) -> Tuple[float, float, float, float]:
    """Point estimate, 95% percentile CI, and a two-sided bootstrap p-value for H0: stat = 0.

    ``stat`` receives an integer index array (with repetition) into the observations.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    if len(uniq) < MIN_BLOCKS:
        return float(stat(np.arange(n_obs))), np.nan, np.nan, np.nan
    members = {b: np.flatnonzero(blocks == b) for b in uniq}
    point = stat(np.arange(n_obs))
    draws = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[b] for b in pick])
        v = stat(idx)
        if np.isfinite(v):
            draws.append(v)
    draws = np.asarray(draws)
    if len(draws) < 50:
        return point, np.nan, np.nan, np.nan
    lo, hi = np.percentile(draws, [2.5, 97.5])
    # Centred test of H0: stat = 0. Under H0 the bootstrap spread is the sampling spread, so the p-value is the share
    # of draws at least as far from the estimate as zero is from the estimate (percentile inversion would be biased).
    p = float(np.mean(np.abs(draws - point) >= abs(point)))
    return float(point), float(lo), float(hi), float(min(1.0, max(p, 1.0 / len(draws))))


def spearman_stat(x: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], float]:
    def f(idx):
        xi, yi = x[idx], y[idx]
        ok = np.isfinite(xi) & np.isfinite(yi)
        if ok.sum() < 30 or np.unique(xi[ok]).size < 2:
            return np.nan
        return float(sps.spearmanr(xi[ok], yi[ok]).correlation)
    return f


def benjamini_hochberg(p: Sequence[float], family_size: int | None = None) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    denominator = m if family_size is None else family_size
    if denominator < len(p):
        raise ValueError("family size smaller than submitted family")
    ranked = pv[order] * denominator / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(q, 1.0)
    out[ok] = adj
    return out


class Standardizer:
    """Mean and standard deviation estimated on training rows only."""

    def __init__(self, cols: List[str]):
        self.cols = cols
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None

    def fit(self, df: pd.DataFrame, idx: np.ndarray) -> "Standardizer":
        X = df.loc[idx, self.cols].to_numpy(float)
        self.mu = np.nanmean(X, axis=0)
        self.sd = np.nanstd(X, axis=0)
        self.sd[self.sd == 0] = 1.0
        return self

    def transform(self, df: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
        return (df.loc[idx, self.cols].to_numpy(float) - self.mu) / self.sd


def direction_rows(grid: pd.DataFrame, idx: np.ndarray, horizon: int) -> np.ndarray:
    """Rows with a non-tie direction label at this horizon (ties are excluded from directional metrics)."""
    y = grid.loc[idx, f"y{horizon}"].to_numpy(float)
    return idx[np.isfinite(y) & (y != 0)]


def fit_logistic(grid: pd.DataFrame, split: Split, cols: List[str], horizon: int, C: float,
                 common_cols: List[str] | None = None):
    """L2-regularised logistic regression for direction, standardised on training data only."""
    tr = direction_rows(grid, split.train, horizon)
    tr = tr[np.isfinite(grid.loc[tr, cols if common_cols is None else common_cols].to_numpy(float)).all(axis=1)]
    sc = Standardizer(cols).fit(grid, tr)
    Xtr = sc.transform(grid, tr)
    ytr = (grid.loc[tr, f"y{horizon}"].to_numpy(float) > 0).astype(int)
    clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
    return clf, sc


def evaluate_logistic(grid: pd.DataFrame, idx: np.ndarray, clf, sc: Standardizer, cols: List[str], horizon: int) -> Dict:
    rows = direction_rows(grid, idx, horizon)
    rows = rows[np.isfinite(grid.loc[rows, cols].to_numpy(float)).all(axis=1)]
    if len(rows) < 30:
        return {"n": len(rows)}
    X = sc.transform(grid, rows)
    y = (grid.loc[rows, f"y{horizon}"].to_numpy(float) > 0).astype(int)
    p = clf.predict_proba(X)[:, 1]
    majority = max(y.mean(), 1 - y.mean())
    return {"n": int(len(rows)), "accuracy": float(((p > 0.5) == y).mean()), "majority_baseline": float(majority),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
            "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
            "rows": rows, "p": p, "y": y}


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    cat = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = cat == b
        if m.sum():
            rows.append({"bin": b, "mean_predicted": p[m].mean(), "observed_up_rate": y[m].mean(), "n": int(m.sum())})
    return pd.DataFrame(rows)


def partial_rank_corr_stat(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Callable[[np.ndarray], float]:
    """Partial Spearman correlation of x and y controlling for z (ranks residualised on rank(z), then correlated)."""
    def f(idx):
        xi, yi, zi = x[idx], y[idx], z[idx]
        ok = np.isfinite(xi) & np.isfinite(yi) & np.isfinite(zi)
        if ok.sum() < 30:
            return np.nan
        rx = sps.rankdata(xi[ok]); ry = sps.rankdata(yi[ok]); rz = sps.rankdata(zi[ok])
        A = np.column_stack([np.ones_like(rz), rz])
        ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
        ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
        if np.std(ex) == 0 or np.std(ey) == 0:
            return np.nan
        return float(np.corrcoef(ex, ey)[0, 1])
    return f
