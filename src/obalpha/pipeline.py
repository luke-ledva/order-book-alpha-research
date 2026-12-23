"""End-to-end research pipeline: hypotheses H1–H6, models 1–3, execution, and robustness.

``run_pipeline(states, trades, cfg)`` returns plain data structures (DataFrames and dicts). It is used by the
research script and by tests on the synthetic session.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

from .dataset import FEATURES, HORIZONS, NS, build_grid
from .execution import ExecConfig, apply_fees, equity_stats, simulate_gross
from .research import (Split, benjamini_hochberg, block_bootstrap, block_ids, calibration_table,
                       chronological_split, direction_rows, evaluate_logistic, fit_logistic, partial_rank_corr_stat,
                       spearman_stat)

C_GRID = (0.01, 0.1, 1.0, 10.0)
MODEL2_COLS = FEATURES
MODEL1_COLS = ["obi5"]
H2_BASE = ["obi5"]
H2_FULL = ["obi5", "ofi1", "ofi5"]
H4_BASE = ["obi5", "ofi1", "ofi5", "micro_dev", "spread", "depth10", "rvol60"]
H4_FULL = H4_BASE + ["tp5", "tp30"]


@dataclass
class PipelineConfig:
    depth_label: str = "10"
    exec_cfg: ExecConfig = field(default_factory=ExecConfig)
    B: int = 1000
    fee_grid_taker: tuple = (0.0010, 0.0026, 0.0040, 0.0080)
    fee_grid_maker: tuple = (0.0, 0.0016, 0.0025, 0.0040)


def _logloss_rows(clf, sc, grid, idx, cols, h):
    ev = evaluate_logistic(grid, idx, clf, sc, cols, h)
    return ev


def availability_clock(df: pd.DataFrame) -> pd.DataFrame:
    """Re-index a table by receipt time. A strategy can only act on a message once it has been received, and receipt
    lags the exchange timestamp by tens to hundreds of milliseconds. Using exchange time would leak that lag."""
    out = df.copy()
    out["exch_ts_ns"] = out["ts_ns"]
    out["ts_ns"] = out["rx_ns"].astype("int64")
    return out


def run_pipeline(states: pd.DataFrame, trades: pd.DataFrame, cfg: PipelineConfig) -> Dict:
    states = availability_clock(states)
    trades = availability_clock(trades)
    st = states.sort_values("ts_ns").reset_index(drop=True)
    t0, t1 = int(st.ts_ns.min()), int(st.ts_ns.max())
    grid = build_grid(st, trades, t0, t1)
    out = run_grid_research(grid, cfg)
    # Legacy economics only: known execution defects documented in AUDIT.md. Not for prospective evidence.
    split = out["split"]
    return legacy_execution(st, trades, grid, split, cfg, out)


def run_grid_research(grid: pd.DataFrame, cfg: PipelineConfig, bounds: tuple[int, int] | None = None) -> Dict:
    """Predictive H1–H5 only. No economic claim or H6 execution run."""
    split = chronological_split(grid, bounds)
    out: Dict = {"split_sizes": {k: int(len(v)) for k, v in split.__dict__.items()},
                 "valid_seconds": int(grid.valid.sum()), "total_seconds": int(len(grid))}

    # ---- descriptive: spread, depth, imbalance distribution ----
    v = grid[grid.valid]
    out["descriptive"] = {"median_spread": float(v.spread.median()), "median_depth10": float(v.depth10.median()),
                          "obi5_mean": float(v.obi5.mean()), "obi5_sd": float(v.obi5.std()),
                          "tie_share_5s": float((v.y5.dropna() == 0).mean())}
    tests: List[Dict] = []

    # ---- H1: OBI rank correlation with future midpoint return, each depth and horizon ----
    test_idx = split.test
    tblocks = block_ids(grid.loc[test_idx, "t_ns"].to_numpy(np.int64))
    h1_rows = []
    for k in ("obi1", "obi5", "obi10"):
        for h in HORIZONS:
            x = grid.loc[test_idx, k].to_numpy(float)
            y = grid.loc[test_idx, f"ret{h}"].to_numpy(float)
            pt, lo, hi, p = block_bootstrap(spearman_stat(x, y), len(test_idx), tblocks, cfg.B)
            h1_rows.append({"hypothesis": "H1", "signal": k, "horizon_s": h, "rho": pt, "ci_lo": lo, "ci_hi": hi, "p": p})
    tests += h1_rows

    # ---- H2: OFI adds information beyond OBI (held-out log-loss gain), each horizon ----
    h2_rows = []
    for h in HORIZONS:
        base_clf, base_sc = fit_logistic(grid, split, H2_BASE, h, C=1.0, common_cols=H2_FULL)
        full_clf, full_sc = fit_logistic(grid, split, H2_FULL, h, C=1.0)
        rows_b = direction_rows(grid, test_idx, h)
        rows_b = rows_b[np.isfinite(grid.loc[rows_b, H2_FULL].to_numpy(float)).all(axis=1)]
        pb = base_clf.predict_proba(base_sc.transform(grid, rows_b))[:, 1]
        pf = full_clf.predict_proba(full_sc.transform(grid, rows_b))[:, 1]
        y = (grid.loc[rows_b, f"y{h}"].to_numpy(float) > 0).astype(int)
        lb = -(y * np.log(np.clip(pb, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - pb, 1e-6, 1)))
        lf = -(y * np.log(np.clip(pf, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - pf, 1e-6, 1)))
        gain = lb - lf  # positive = augmented model is better
        blk = block_ids(grid.loc[rows_b, "t_ns"].to_numpy(np.int64))
        pt, lo, hi, p = block_bootstrap(lambda idx, g=gain: float(np.mean(g[idx])), len(gain), blk, cfg.B)
        h2_rows.append({"hypothesis": "H2", "signal": "ofi1+ofi5 beyond obi5", "horizon_s": h, "rho": pt,
                        "ci_lo": lo, "ci_hi": hi, "p": p, "metric": "log-loss gain"})
    tests += h2_rows

    # ---- H3: microprice vs midpoint-trend direction (test-set accuracy difference) ----
    h3_rows = []
    for h in HORIZONS:
        rows = direction_rows(grid, test_idx, h)
        rows = rows[np.isfinite(grid.loc[rows, ["micro_dev", "midtrend10"]].to_numpy(float)).all(axis=1)]
        if len(rows) < 30:
            h3_rows.append({"hypothesis":"H3", "signal":"microprice minus midtrend10 accuracy", "horizon_s":h,
                            "rho":np.nan,"ci_lo":np.nan,"ci_hi":np.nan,"p":np.nan,"n":len(rows)})
            continue
        y = (grid.loc[rows, f"y{h}"].to_numpy(float) > 0)
        pm = np.sign(grid.loc[rows, "micro_dev"].to_numpy(float))
        pt_ = np.sign(grid.loc[rows, "midtrend10"].to_numpy(float))
        keep = (pm != 0) & (pt_ != 0)
        cm = (pm > 0) == y
        ct = (pt_ > 0) == y
        if keep.sum() < 30:
            h3_rows.append({"hypothesis":"H3", "signal":"microprice minus midtrend10 accuracy", "horizon_s":h,
                            "rho":np.nan,"ci_lo":np.nan,"ci_hi":np.nan,"p":np.nan,"n":int(keep.sum())})
            continue
        diff = (cm.astype(float) - ct.astype(float))[keep]
        blk = block_ids(grid.loc[rows, "t_ns"].to_numpy(np.int64))[keep]
        pt, lo, hi, p = block_bootstrap(lambda idx, d=diff: float(np.mean(d[idx])), len(diff), blk, cfg.B)
        h3_rows.append({"hypothesis": "H3", "signal": "microprice minus midtrend10 accuracy", "horizon_s": h,
                        "rho": pt, "ci_lo": lo, "ci_hi": hi, "p": p, "metric": "accuracy difference",
                        "acc_microprice": float(cm[keep].mean()), "acc_midtrend": float(ct[keep].mean()),
                        "n": int(keep.sum())})
    tests += h3_rows

    # ---- H4: trade pressure beyond OBI, OFI and state variables (held-out log-loss gain) ----
    h4_rows = []
    for h in HORIZONS:
        base_clf, base_sc = fit_logistic(grid, split, H4_BASE, h, C=1.0, common_cols=H4_FULL)
        full_clf, full_sc = fit_logistic(grid, split, H4_FULL, h, C=1.0)
        rows_b = direction_rows(grid, test_idx, h)
        rows_b = rows_b[np.isfinite(grid.loc[rows_b, H4_FULL].to_numpy(float)).all(axis=1)]
        pb = base_clf.predict_proba(base_sc.transform(grid, rows_b))[:, 1]
        pf = full_clf.predict_proba(full_sc.transform(grid, rows_b))[:, 1]
        y = (grid.loc[rows_b, f"y{h}"].to_numpy(float) > 0).astype(int)
        lb = -(y * np.log(np.clip(pb, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - pb, 1e-6, 1)))
        lf = -(y * np.log(np.clip(pf, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - pf, 1e-6, 1)))
        gain = lb - lf
        blk = block_ids(grid.loc[rows_b, "t_ns"].to_numpy(np.int64))
        pt, lo, hi, p = block_bootstrap(lambda idx, g=gain: float(np.mean(g[idx])), len(gain), blk, cfg.B)
        h4_rows.append({"hypothesis": "H4", "signal": "trade pressure beyond book features", "horizon_s": h,
                        "rho": pt, "ci_lo": lo, "ci_hi": hi, "p": p, "metric": "log-loss gain"})
    tests += h4_rows

    # ---- H5: decay of rank correlation with horizon, paired block bootstrap on differences ----
    h5_rows = []
    for k in ("obi5", "ofi5"):
        rows = test_idx[np.isfinite(grid.loc[test_idx, [k, "ret1", "ret5", "ret30"]].to_numpy(float)).all(axis=1)]
        if len(rows) < 30:
            for a,b in ((1,5),(5,30)):
                h5_rows.append({"hypothesis":"H5","signal":f"{k}: rho({a}s) - rho({b}s)",
                                "horizon_s":f"{a}-{b}","rho":np.nan,"ci_lo":np.nan,"ci_hi":np.nan,"p":np.nan})
            continue
        blk = block_ids(grid.loc[rows, "t_ns"].to_numpy(np.int64))
        x = grid.loc[rows, k].to_numpy(float)
        ys = {h: grid.loc[rows, f"ret{h}"].to_numpy(float) for h in HORIZONS}
        for a, b in ((1, 5), (5, 30)):
            def diff(idx, a=a, b=b):
                ra = spearman_stat(x, ys[a])(idx)
                rb = spearman_stat(x, ys[b])(idx)
                return ra - rb if np.isfinite(ra) and np.isfinite(rb) else np.nan
            pt, lo, hi, p = block_bootstrap(diff, len(rows), blk, cfg.B)
            h5_rows.append({"hypothesis": "H5", "signal": f"{k}: rho({a}s) - rho({b}s)", "horizon_s": f"{a}-{b}",
                            "rho": pt, "ci_lo": lo, "ci_hi": hi, "p": p, "metric": "difference in rank correlation"})
    tests += h5_rows

    # ---- robustness checks (NOT part of the 22-test family; reported separately) ----
    # (a) Contemporaneity: does OBI predict the forward move after controlling for the move that has just happened?
    # (b) Placebo: OBI lagged by 60 s against the same forward move; should be near zero if the link is real and fast.
    rob_rows = []
    lagged_obi = grid["obi5"].shift(60).where(grid["rvol60"].notna()).to_numpy(float)
    # The previous row’s 1s label is now historical; it already respects discontinuities.
    past1 = grid["ret1"].shift(1).to_numpy(float)
    for h in HORIZONS:
        yv = grid[f"ret{h}"].to_numpy(float)
        obi = grid["obi5"].to_numpy(float)
        for name, fn in (("partial_obi5_given_past1s_move", partial_rank_corr_stat(obi, yv, past1)),
                         ("placebo_obi5_lagged_60s", spearman_stat(lagged_obi, yv))):
            ti = test_idx
            pt, lo, hi, p = block_bootstrap(lambda idx, fn=fn, ti=ti: fn(ti[idx]), len(ti), tblocks, cfg.B)
            rob_rows.append({"check": name, "horizon_s": h, "rho": pt, "ci_lo": lo, "ci_hi": hi, "p": p})
    out["robustness"] = pd.DataFrame(rob_rows)

    # ---- family-wise correction: Benjamini-Hochberg over the prespecified primary family ----
    fam = pd.DataFrame(tests)
    assert len(fam) == 22
    fam["q_bh"] = benjamini_hochberg(fam.p.to_numpy(float), family_size=22)
    fam["supported_positive"] = (fam.q_bh < .10) & (fam.rho > 0)
    out["hypothesis_tests"] = fam

    # ---- models 1–3: direction prediction on the held-out test period ----
    model_rows = []
    cal = {}
    for h in HORIZONS:
        m1, s1 = fit_logistic(grid, split, MODEL1_COLS, h, C=1.0)
        ev1 = evaluate_logistic(grid, test_idx, m1, s1, MODEL1_COLS, h)
        m2, s2 = fit_logistic(grid, split, MODEL2_COLS, h, C=1.0)
        ev2 = evaluate_logistic(grid, test_idx, m2, s2, MODEL2_COLS, h)
        best = None
        for C in C_GRID:  # penalty selected on validation only
            mc, sc = fit_logistic(grid, split, MODEL2_COLS, h, C=C)
            evv = evaluate_logistic(grid, split.val, mc, sc, MODEL2_COLS, h)
            if "log_loss" in evv and (best is None or evv["log_loss"] < best[1]):
                best = (C, evv["log_loss"])
        if best is None:  # validation too small to select C; fall back to the default and say so
            best = (1.0, np.nan)
        m3, s3 = fit_logistic(grid, split, MODEL2_COLS, h, C=best[0])
        ev3 = evaluate_logistic(grid, test_idx, m3, s3, MODEL2_COLS, h)
        for name, ev in (("model1_obi5", ev1), ("model2_all_features", ev2), (f"model3_ridge_C{best[0]}", ev3)):
            if "accuracy" in ev:
                model_rows.append({"model": name, "horizon_s": h, "n": ev["n"], "accuracy": ev["accuracy"],
                                   "majority_baseline": ev["majority_baseline"], "auc": ev["auc"],
                                   "log_loss": ev["log_loss"]})
        if "p" in ev3:
            cal[h] = calibration_table(ev3["p"], ev3["y"])
        out.setdefault("model3_C", {})[h] = best[0]
    out["models"] = pd.DataFrame(model_rows)
    out["calibration"] = cal

    out["grid"] = grid
    out["split"] = split
    return out


def legacy_execution(st, trades, grid, split, cfg, out):
    """Superseded execution module retained for reproducing the pilot; do not treat as H6 evidence."""
    test_idx = split.test
    # ---- execution economics on the test period (5-second horizon signal from model 3) ----
    m3, s3 = fit_logistic(grid, split, MODEL2_COLS, 5, C=out["model3_C"][5])
    # The traded set must depend only on features known at t. Selecting rows by their realised label (for example
    # dropping rows whose future move is zero) would be look-ahead selection, so only feature availability is used.
    rows = test_idx[np.isfinite(grid.loc[test_idx, MODEL2_COLS].to_numpy(float)).all(axis=1)]
    p = m3.predict_proba(s3.transform(grid, rows))[:, 1]
    sig_t = grid.loc[rows, "t_ns"].to_numpy(np.int64) + 0  # signal at the grid second
    direction = np.where(p > 0.5, 1, -1)
    # Execution variants: latency (100 ms, 250 ms) for both modes, and the queue-fill assumption for passive orders.
    # Each variant is simulated once on gross paths; the fee grid is then applied to those paths.
    variants = []
    for lat_ms in (100, 250):
        variants.append(("aggressive", lat_ms, cfg.exec_cfg.queue_fill_share))
        variants.append(("passive", lat_ms, cfg.exec_cfg.queue_fill_share))
    for qs in (0.10, 0.50, 1.00):  # queue-fill sensitivity at the 250 ms base latency
        variants.append(("passive", 250, qs))
    econ = []
    for mode, lat_ms, qs in variants:
        ec = ExecConfig(latency_ns=lat_ms * 1_000_000, size=cfg.exec_cfg.size, queue_fill_share=qs,
                        horizon_s=cfg.exec_cfg.horizon_s, seed=cfg.exec_cfg.seed)
        gross = simulate_gross(st, trades, sig_t, direction, ec, mode)
        for tk in cfg.fee_grid_taker:
            for mk in cfg.fee_grid_maker:
                net = apply_fees(gross, mode, tk, mk)
                s = equity_stats(net)
                s.update({"mode": mode, "taker_fee": tk, "maker_fee": mk, "latency_ms": lat_ms,
                          "queue_fill_share": qs, "size_btc": ec.size, "horizon_s": ec.horizon_s})
                econ.append(s)
    out["execution_grid"] = pd.DataFrame(econ)
    # Adverse selection of passive fills on the test period (descriptive; no model is fitted here).
    from .markout import by_obi_quintile, markouts
    tt = grid.loc[test_idx, "t_ns"]
    mo = markouts(st, trades, int(tt.min()), int(tt.max()))
    out["markouts"] = by_obi_quintile(mo)
    out["grid"] = grid
    out["split"] = split
    return out
