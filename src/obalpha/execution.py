"""Execution simulator for the direction signal, with gross paths separated from fees.

Model (see DESIGN.md section 8). Gross paths are simulated once per mode and latency; fee schedules are applied
afterwards, so a fee grid never changes which trades happen.

* Signals are evaluated at the 1-second grid time t. An order sent at t reaches the book at t + latency.
* Aggressive: buy at the ask (sell at the bid) at t + latency, exit at the opposite touch after the holding period H
  plus latency. Trades are skipped when the touch at entry or exit displays less than ``size``. Fee: taker, per leg.
* Passive: rest a bid (ask) at the touch observed at t. The order fills only if a trade executes through our price
  within (t, t + H]. Only ``queue_fill_share`` of those signals are assumed to reach the front of the queue and fill
  (a queue-position haircut; the share is a stated assumption, not an estimate). A filled position is exited
  aggressively at fill time + H + latency. Fee: maker on entry, taker on exit.
* One position at a time: a new signal is ignored while a position is open (inventory limit).
* No trade: zero position, zero PnL.

Gross PnL is the price return on the executed legs (fraction of entry price, converted to bp). Spread cost is
included through the executed prices, not as a separate charge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

NS = 1_000_000_000


@dataclass(frozen=True)
class ExecConfig:
    latency_ns: int = 250_000_000
    size: float = 0.01          # BTC per trade (must be <= displayed touch quantity to trade aggressively)
    queue_fill_share: float = 0.25
    horizon_s: int = 5
    seed: int = 0


def simulate_gross(states: pd.DataFrame, trades: pd.DataFrame, signal_times: np.ndarray, direction: np.ndarray,
                   cfg: ExecConfig, mode: str) -> pd.DataFrame:
    """Gross trade paths for signals (grid time, direction in {+1, -1, 0}). No fees."""
    if mode not in ("aggressive", "passive"):
        raise ValueError(mode)
    st = states.sort_values("ts_ns").reset_index(drop=True)
    sts = st["ts_ns"].to_numpy(np.int64)
    tr = trades.sort_values("ts_ns").reset_index(drop=True)
    tts = tr["ts_ns"].to_numpy(np.int64)
    tside = tr["side"].to_numpy()
    tprice = tr["price"].to_numpy(float)
    H, L = cfg.horizon_s * NS, cfg.latency_ns
    last_ts = sts[-1]
    bid1, ask1 = st["bid1"].to_numpy(float), st["ask1"].to_numpy(float)
    bq1, aq1 = st["bid1_qty"].to_numpy(float), st["ask1_qty"].to_numpy(float)

    def at(t):
        return np.searchsorted(sts, t, side="right") - 1

    rows = []
    busy_until = -1
    rng = np.random.default_rng(cfg.seed)
    order = np.argsort(signal_times, kind="stable")
    for k in order:
        t, d = int(signal_times[k]), int(direction[k])
        if d == 0 or t <= busy_until:
            continue
        ie, ix, ip = at(t + L), at(t + H + L), at(t)
        if ie < 0 or ip < 0 or ix < 0 or t + H + L > last_ts:
            continue
        if mode == "aggressive":
            if d > 0:
                if aq1[ie] < cfg.size or bq1[ix] < cfg.size:
                    continue
                entry, exit_ = ask1[ie], bid1[ix]
                gross = (exit_ - entry) / entry
                fill_ns = t + L
            else:
                if bq1[ie] < cfg.size or aq1[ix] < cfg.size:
                    continue
                entry, exit_ = bid1[ie], ask1[ix]
                gross = (entry - exit_) / entry
                fill_ns = t + L
            exit_ns = t + H + L
        else:
            # Passive: our price is the touch at signal time t; fills come from trades in (t, t + H].
            lo = np.searchsorted(tts, t, side="right")
            hi = np.searchsorted(tts, t + H, side="right")
            if d > 0:
                price = bid1[ip]
                hit = np.flatnonzero((tside[lo:hi] == "sell") & (tprice[lo:hi] <= price))
            else:
                price = ask1[ip]
                hit = np.flatnonzero((tside[lo:hi] == "buy") & (tprice[lo:hi] >= price))
            # Queue haircut: the draw is taken for every signal, so the random stream does not depend on fills.
            u = rng.random()
            if hit.size == 0 or u >= cfg.queue_fill_share:
                continue
            fill_ns = int(tts[lo + hit[0]])
            exit_ns = fill_ns + H + L
            if exit_ns > last_ts:
                continue
            ix = at(exit_ns)
            if ix < 0:
                continue
            entry = price
            if d > 0:
                exit_ = bid1[ix]
                gross = (exit_ - entry) / entry
            else:
                exit_ = ask1[ix]
                gross = (entry - exit_) / entry
        rows.append({"signal_ns": t, "direction": d, "fill_ns": fill_ns, "exit_ns": exit_ns,
                     "entry": float(entry), "exit": float(exit_), "gross_bps": float(gross * 1e4)})
        busy_until = exit_ns
    return pd.DataFrame(rows, columns=["signal_ns", "direction", "fill_ns", "exit_ns", "entry", "exit", "gross_bps"])


def apply_fees(gross: pd.DataFrame, mode: str, taker_fee: float, maker_fee: float) -> pd.DataFrame:
    """Net PnL in bp for a fee schedule. Fees are fractions of notional per leg."""
    out = gross.copy()
    fee_bps = (2 * taker_fee if mode == "aggressive" else maker_fee + taker_fee) * 1e4
    out["fee_bps"] = fee_bps
    out["net_bps"] = out["gross_bps"] - fee_bps
    return out


def equity_stats(net: pd.DataFrame) -> Dict[str, float]:
    if net.empty:
        return {"n_trades": 0, "mean_net_bps": np.nan, "total_net_bps": 0.0, "max_drawdown_bps": 0.0,
                "win_rate": np.nan, "mean_gross_bps": np.nan}
    pnl = net["net_bps"].to_numpy(float)
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return {"n_trades": int(len(pnl)), "mean_net_bps": float(pnl.mean()), "total_net_bps": float(cum[-1]),
            "max_drawdown_bps": float((cum - peak).min()), "win_rate": float((pnl > 0).mean()),
            "mean_gross_bps": float(net["gross_bps"].mean())}
