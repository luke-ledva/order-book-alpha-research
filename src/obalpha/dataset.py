"""Builds the 1-second research grid: features (A–F) using only past data, and midpoint labels at 1, 5 and 30 seconds.

Conventions (see DESIGN.md):
* grid times are every 1 s on the exchange clock;
* a grid point uses the last valid book state at or before it, and is invalid if that state is older than MAX_AGE;
* a state-to-state transition that crosses a gap longer than MAX_AGE is not used for OFI;
* labels use the last valid state at or before t+h; the sign of the midpoint change defines the direction.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

NS = 1_000_000_000
MAX_AGE_NS = 5 * NS
HORIZONS = (1, 5, 30)
FEATURES = ["obi1", "obi5", "obi10", "ofi1", "ofi5", "micro_dev", "spread", "depth10", "conc1",
            "tp5", "tp30", "midtrend10", "rvol60"]


def _state_arrays(states: pd.DataFrame, invalid_times: np.ndarray | None = None,
                  prior_resync_ns: int | None = None) -> Dict[str, np.ndarray]:
    s = states.sort_values(["ts_ns", "rx_ns"]).drop_duplicates("ts_ns", keep="last").reset_index(drop=True)
    ts = s["ts_ns"].to_numpy(dtype=np.int64)
    invalid = np.sort(np.asarray([] if invalid_times is None else invalid_times, dtype=np.int64))
    resync = s["resync"].to_numpy(bool) if "resync" in s else np.zeros(len(s), dtype=bool)
    rs = ts[resync]
    if prior_resync_ns is not None:
        rs = np.unique(np.append(rs, prior_resync_ns))
    elif not len(rs) or rs[0] > ts[0]:
        # A sliced, already-reconstructed book can start mid-session; callers using invalid events supply context.
        rs = np.insert(rs, 0, ts[0])
    last_resync = np.searchsorted(rs, ts, side="right") - 1
    last_invalid = np.searchsorted(invalid, ts, side="right") - 1
    invalid_before = np.full(len(ts), np.iinfo(np.int64).min, dtype=np.int64)
    seen_invalid = last_invalid >= 0
    invalid_before[seen_invalid] = invalid[last_invalid[seen_invalid]]
    book_valid = (last_resync >= 0) & (rs[np.maximum(last_resync, 0)] > invalid_before)
    discontinuity = (np.diff(ts) > MAX_AGE_NS) | resync[1:] | (np.diff(last_invalid) != 0)
    segment = np.concatenate([[0], np.cumsum(discontinuity)])
    bid1, ask1 = s["bid1"].to_numpy(float), s["ask1"].to_numpy(float)
    bq, aq = s["bid1_qty"].to_numpy(float), s["ask1_qty"].to_numpy(float)
    # Order flow imbalance, level 1, per Cont, Kukanov & Stoikov (2014). Undefined across gaps.
    e = np.full(len(s), np.nan)
    if len(s) > 1:
        db = np.diff(bid1)
        da = np.diff(ask1)
        bid_term = np.where(db > 0, bq[1:], np.where(db < 0, -np.concatenate([[np.nan], bq[:-1]])[1:], bq[1:] - np.concatenate([[np.nan], bq[:-1]])[1:]))
        ask_term = np.where(da < 0, aq[1:], np.where(da > 0, -np.concatenate([[np.nan], aq[:-1]])[1:], aq[1:] - np.concatenate([[np.nan], aq[:-1]])[1:]))
        ok = ~discontinuity & book_valid[1:] & book_valid[:-1]
        e[1:] = np.where(ok, bid_term - ask_term, np.nan)
    else:
        ok = np.array([], dtype=bool)
    e0 = np.nan_to_num(e, nan=0.0)
    cum_ofi = np.cumsum(e0)
    gap = np.zeros(len(s))
    gap[1:] = (~ok).astype(float) if len(s) > 1 else 0
    gap_cum = np.cumsum(gap)
    return {"gap_cum": gap_cum, "ts": ts, "segment": segment, "book_valid": book_valid,
            "invalid_times": invalid, "bid1": bid1, "ask1": ask1, "bq": bq, "aq": aq, "cum_ofi": cum_ofi,
            "bv1": s["bv1"].to_numpy(float), "av1": s["av1"].to_numpy(float),
            "bv5": s["bv5"].to_numpy(float), "av5": s["av5"].to_numpy(float),
            "bv10": s["bv10"].to_numpy(float), "av10": s["av10"].to_numpy(float)}


def build_grid(states: pd.DataFrame, trades: pd.DataFrame, start_ns: int, end_ns: int,
               invalid_times: np.ndarray | None = None, prior_resync_ns: int | None = None,
               observed_end_ns: int | None = None) -> pd.DataFrame:
    if len(states) < 2:
        raise ValueError("need at least two valid book states")
    A = _state_arrays(states, invalid_times, prior_resync_ns)
    grid = np.arange((start_ns // NS) * NS, (end_ns // NS) * NS + 1, NS, dtype=np.int64)
    ts = A["ts"]

    def idx_at(t):
        return np.searchsorted(ts, t, side="right") - 1

    i = idx_at(grid)
    valid = (i >= 0)
    i_safe = np.clip(i, 0, len(ts) - 1)
    invalid = A["invalid_times"]
    seg = A["segment"]

    def usable_at(t, idx):
        safe = np.clip(idx, 0, len(ts) - 1)
        ok = (idx >= 0) & (t - ts[safe] <= MAX_AGE_NS) & A["book_valid"][safe]
        # Even before a new book arrives, an observed invalid/reject/error invalidates the old book.
        if len(invalid):
            ix = np.searchsorted(invalid, t, side="right") - 1
            ok &= (ix < 0) | (invalid[np.maximum(ix, 0)] < ts[safe])
        return ok

    valid &= usable_at(grid, i)

    def same_lookback(seconds):
        j = idx_at(grid - seconds * NS)
        return valid & usable_at(grid - seconds * NS, j) & (seg[np.maximum(j, 0)] == seg[i_safe])
    mid = (A["bid1"] + A["ask1"]) / 2
    spread = A["ask1"] - A["bid1"]

    out = pd.DataFrame({"t_ns": grid, "valid": valid})
    g = lambda arr: np.where(valid, arr[i_safe], np.nan)  # noqa: E731
    out["mid"] = g(mid)
    out["spread"] = g(spread)
    out["obi1"] = (g(A["bv1"]) - g(A["av1"])) / (g(A["bv1"]) + g(A["av1"]))
    out["obi5"] = (g(A["bv5"]) - g(A["av5"])) / (g(A["bv5"]) + g(A["av5"]))
    out["obi10"] = (g(A["bv10"]) - g(A["av10"])) / (g(A["bv10"]) + g(A["av10"]))
    out["depth10"] = g(A["bv10"]) + g(A["av10"])
    out["conc1"] = g(A["bq"]) / g(A["bv10"])
    # Microprice deviation from midpoint, in units of the spread (positive = microprice above midpoint).
    micro = (g(A["ask1"]) * g(A["bq"]) + g(A["bid1"]) * g(A["aq"])) / (g(A["bq"]) + g(A["aq"]))
    out["micro_dev"] = np.where(out["spread"] > 0, (micro - out["mid"]) / out["spread"], np.nan)
    cum = A["cum_ofi"]
    gaps = A["gap_cum"]  # number of over-long gaps before each state; a window containing one is undefined
    for w, name in ((1, "ofi1"), (5, "ofi5")):
        j = idx_at(grid - w * NS)
        jc = np.clip(j, 0, len(cum) - 1)
        base = np.where(j >= 0, cum[jc], 0.0)
        crossed = np.where(j >= 0, gaps[i_safe] - gaps[jc], 1)
        out[name] = np.where(crossed == 0, cum[i_safe] - base, np.nan)
        out.loc[~same_lookback(w), name] = np.nan

    # Trade pressure from exchange-reported taker side: (buy volume - sell volume) / total volume in the window.
    if len(trades):
        tr = trades.sort_values("ts_ns")
        if "snapshot" in tr:
            tr = tr[~tr.snapshot.astype(bool)]
        tts = tr["ts_ns"].to_numpy(np.int64)
        signed = np.where(tr["side"].to_numpy() == "buy", 1.0, -1.0) * tr["qty"].to_numpy(float)
        vol = tr["qty"].to_numpy(float)
        cs, cv = np.concatenate([[0.0], np.cumsum(signed)]), np.concatenate([[0.0], np.cumsum(vol)])
        for w, name in ((5, "tp5"), (30, "tp30")):
            hi = np.searchsorted(tts, grid, side="right")
            lo = np.searchsorted(tts, grid - w * NS, side="right")
            S, V = cs[hi] - cs[lo], cv[hi] - cv[lo]
            out[name] = np.where((V > 0) & same_lookback(w), S / np.where(V > 0, V, 1), np.nan)
    else:
        out["tp5"] = out["tp30"] = np.nan

    # Midpoint trend over 10 s (past only), and realised volatility of 1-second log midpoint returns over 60 s.
    j10 = idx_at(grid - 10 * NS)
    mid10 = np.where(j10 >= 0, mid[np.clip(j10, 0, len(mid) - 1)], np.nan)
    out["midtrend10"] = (out["mid"] - mid10).where(same_lookback(10))
    lr = np.log(out["mid"]).diff()
    out["rvol60"] = lr.rolling(60, min_periods=30).std().where(same_lookback(60))

    # Labels: midpoint at t+h (last valid state at or before t+h).
    for h in HORIZONS:
        k = idx_at(grid + h * NS)
        ok = usable_at(grid + h * NS, k) & (grid + h * NS <= min(ts[-1] if observed_end_ns is None else observed_end_ns, end_ns))
        k_safe = np.clip(k, 0, len(ts) - 1)
        ok &= seg[k_safe] == seg[i_safe]
        fut = np.where(ok, mid[k_safe], np.nan)
        ret = (fut - out["mid"]) / out["mid"] * 1e4  # basis points
        out[f"ret{h}"] = ret
        out[f"y{h}"] = np.sign(ret)  # +1 up, -1 down, 0 tie, NaN unlabelled
    out.loc[~valid, [c for c in out.columns if c.startswith(("y", "ret"))]] = np.nan
    return out
