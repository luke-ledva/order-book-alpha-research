"""Causal, touch-only order lifecycle. See EXECUTION_DESIGN.md for assumptions."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

NS = 1_000_000_000
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    latency_ns: int = 250_000_000
    hold_ns: int = 5 * NS
    expiry_ns: int = 5 * NS
    max_age_ns: int = 5 * NS
    size: float = .01
    taker_bps: float = 10.
    maker_bps: float = 5.
    mode: str = "aggressive"
    queue: str = "through"
    hybrid_spread_bps: float = 1.

    def __post_init__(self):
        if self.mode not in {"aggressive", "passive", "hybrid"} or self.queue not in {"through", "at_touch"}:
            raise ValueError("unknown execution mode/queue")
        if min(self.hold_ns, self.expiry_ns, self.max_age_ns) <= 0 or self.latency_ns < 0:
            raise ValueError("bad time parameter")
        if not np.isfinite([self.size, self.taker_bps, self.maker_bps, self.hybrid_spread_bps]).all() or self.size <= 0 or min(self.taker_bps, self.maker_bps, self.hybrid_spread_bps) < 0:
            raise ValueError("bad size/fee/spread parameter")


def _ordered(x):
    a = np.asarray(x, dtype=np.int64)
    if np.any(np.diff(a) < 0):
        raise ValueError("nonmonotonic receipt clock")
    return a


class Book:
    def __init__(self, states, invalid_times, cfg):
        self.t = _ordered(states.rx_ns)
        if not len(self.t):
            raise ValueError("empty book")
        self.x = states[["bid1", "ask1", "bid1_qty", "ask1_qty"]].to_numpy(float)
        self.resync = self.t[states.resync.to_numpy(bool)]
        self.invalid = _ordered(invalid_times)
        self.age = cfg.max_age_ns
        gaps = self.t[:-1][np.diff(self.t) > self.age] + self.age + 1
        malformed = self.t[~(np.isfinite(self.x).all(axis=1) &
                            (self.x[:, 0] > 0) & (self.x[:, 1] > self.x[:, 0]) &
                            (self.x[:, 2:] > 0).all(axis=1))]
        self.invalid = np.union1d(self.invalid, malformed)
        self.breaks = np.unique(np.concatenate([gaps, self.invalid, self.resync,
                                               [self.t[-1] + self.age + 1]]))

    def at(self, t):
        i = np.searchsorted(self.t, t, side="right") - 1
        if i < 0 or t - self.t[i] > self.age:
            return -1
        # Invalid events win timestamp ties; recovery requires a later snapshot.
        e = np.searchsorted(self.invalid, t, side="right") - 1
        r = np.searchsorted(self.resync, t, side="right") - 1
        if e >= 0 and (r < 0 or self.resync[r] <= self.invalid[e]):
            return -1
        z = self.x[i]
        if not np.isfinite(z).all() or not (0 < z[0] < z[1]) or min(z[2:]) <= 0:
            return -1
        return i

    def next_break(self, t):
        j = np.searchsorted(self.breaks, t, side="right")
        return int(self.breaks[j]) if j < len(self.breaks) else np.iinfo(np.int64).max

    def touch(self, i, d):
        p = 1 if d == 1 else 0
        return self.x[i, p], self.x[i, p + 2]


class TouchLedger:
    """Conservative displayed liquidity budget by side, across attempts.

    Unchanged price/size never replenishes the simulated budget. At an
    unchanged price only observed increases in size credit new quantity.
    Changes between sampled observations that revert are not inferred.
    """
    def __init__(self, book):
        self.book = book
        self.previous = {}

    def available(self, i, d):
        px, shown = self.book.touch(i, d)
        old = self.previous.get(d)
        if old is None or old[0] != px:
            residual = shown
        else:
            residual = max(0., min(shown, old[2] + shown - old[1]))
        self.previous[d] = (px, shown, residual)
        return px, residual

    def take(self, i, d, want):
        px, avail = self.available(i, d)
        amount = min(want, avail)
        shown = self.previous[d][1]
        self.previous[d] = (px, shown, avail - amount)
        return px, amount


def simulate(states: pd.DataFrame, trades: pd.DataFrame, signals: pd.DataFrame,
             invalid_times, end_ns: int, cfg: Config) -> pd.DataFrame:
    """Input: receipt-ordered single-symbol states/trades, signals with t_ns/direction.
    Never inspect a future exit to decide whether to enter. One row per nonzero
    signal including blocked/nonfill attempts. Input end is an outcome-free boundary.
    """
    b = Book(states, invalid_times, cfg)
    ledger = TouchLedger(b)
    if end_ns < b.t[0]:
        raise ValueError("window ends before book")
    _ordered(trades.rx_ns)
    tr = trades[~trades.snapshot.astype(bool)]
    rx = tr.rx_ns.to_numpy(np.int64)
    ex = tr.ts_ns.to_numpy(np.int64)
    side, price, qty = tr.side.to_numpy(), tr.price.to_numpy(float), tr.qty.to_numpy(float)
    if not (np.isfinite(price).all() and np.isfinite(qty).all() and (price > 0).all() and (qty > 0).all()):
        raise ValueError("invalid trade price or quantity")
    times = _ordered(signals.t_ns)
    ds = signals.direction.to_numpy()
    if len(np.unique(times)) != len(times) or not np.isin(ds, [-1, 0, 1]).all():
        raise ValueError("invalid signal keys or directions")
    busy = -1
    rows = []
    for t, d in zip(times, ds):
        t, d = int(t), int(d)
        if d == 0:
            continue
        if t >= end_ns:
            raise ValueError("signal outside window")
        row = dict(signal_ns=t, direction=d, mode=cfg.mode, status="pending", attempted=False,
                   fill_ns=None, exit_ns=None, entry_price=np.nan, entry_qty=0., exit_qty=0.,
                   exit_notional=0., entry_notional=0., remaining_qty=0., terminal_signed_qty=0.,
                   terminal_mark_usd=0., fee_usd=0., terminal_fee_usd=0.,
                   gross_usd=0., net_usd=0., crossed_gap=False, unmarked=False,
                   requested_notional=np.nan, requested_qty=cfg.size, busy_until_ns=None)
        rows.append(row)
        ip = b.at(t)
        if ip >= 0:
            row["requested_notional"] = cfg.size * b.x[ip, :2].mean()
        if t <= busy:
            row["status"] = "busy"
            continue
        if ip < 0:
            row["status"] = "invalid_signal"
            continue
        mode = cfg.mode
        if mode == "hybrid":
            bid, ask = b.x[ip, :2]
            mode = "passive" if (ask - bid) / ((ask + bid) / 2) * 1e4 >= cfg.hybrid_spread_bps else "aggressive"
        row["mode"] = mode
        row["attempted"] = True
        arrival = t + cfg.latency_ns
        busy = min(arrival, end_ns)
        row["busy_until_ns"] = busy
        if arrival >= end_ns:
            row["status"] = "entry_window_end"
            continue
        ie = b.at(arrival)
        if ie < 0 or b.next_break(t) <= arrival:
            row["status"] = "invalid_arrival"
            continue
        if mode == "aggressive":
            entry, filled = ledger.take(ie, d, cfg.size)
            fill = arrival
            if filled <= EPS:
                row["status"] = "no_touch_liquidity"
                continue
        else:
            entry, _ = b.touch(ip, -d)
            opposite, _ = b.touch(ie, d)
            if d * (entry - opposite) >= 0:
                row["status"] = "post_only_reject"
                continue
            own, ahead = b.touch(ie, -d)
            if cfg.queue == "at_touch" and own != entry:
                row["status"] = "unknown_queue"
                continue
            break_at = min(b.next_break(arrival), int(b.t[-1]) + b.age + 1)
            expiry = min(arrival + cfg.expiry_ns, end_ns)
            busy = min(break_at, expiry)
            row["busy_until_ns"] = busy
            lo = np.searchsorted(rx, arrival, side="right")
            hi = np.searchsorted(rx, busy, side="left")
            filled, fill = 0., None
            for j in range(lo, hi):
                if ex[j] <= arrival or ex[j] > rx[j] or side[j] != ("sell" if d == 1 else "buy") or b.at(int(rx[j])) < 0:
                    continue
                cross = d * (price[j] - entry)
                if cross < 0:
                    filled = min(cfg.size, qty[j])
                elif cross == 0 and cfg.queue == "at_touch":
                    filled = min(cfg.size, max(0., qty[j] - ahead))
                    ahead = max(0., ahead - qty[j])
                if filled > EPS:
                    fill = int(rx[j])
                    break
            if fill is None:
                row["status"] = "gap_cancel" if break_at <= expiry else "expired"
                continue
        row.update(fill_ns=fill, entry_price=entry, entry_qty=filled, entry_notional=entry * filled)
        entry_fee = entry * filled * (cfg.taker_bps if mode == "aggressive" else cfg.maker_bps) / 1e4
        due = fill + cfg.hold_ns + cfg.latency_ns
        remaining = filled
        exit_notional = 0.
        last_exit = None
        # First exit at due, later attempts only on newly received states.
        if due <= end_ns:
            j = np.searchsorted(b.t, due, side="right")
            attempt = due
            while attempt <= end_ns:
                ix = b.at(attempt)
                if ix >= 0:
                    px, amount = ledger.take(ix, -d, remaining)
                    remaining -= amount
                    exit_notional += amount * px
                    if amount > EPS:
                        last_exit = attempt
                    if remaining <= EPS:
                        remaining = 0.
                        break
                if j >= len(b.t):
                    break
                attempt = int(b.t[j])
                j = np.searchsorted(b.t, attempt, side="right")
        busy = int(last_exit) if remaining == 0 else end_ns
        mark, mark_fee = 0., 0.
        unmarked = False
        if remaining > EPS:
            it = b.at(end_ns)
            if it < 0:
                unmarked = True
            else:
                px, avail = ledger.available(it, -d)
                if avail + EPS < remaining:
                    unmarked = True
                else:
                    mark = remaining * px
                    mark_fee = mark * cfg.taker_bps / 1e4
        fee = entry_fee + exit_notional * cfg.taker_bps / 1e4
        gross = d * (exit_notional + mark - entry * filled) if not unmarked else np.nan
        row.update(status="closed" if remaining == 0 else ("unmarked" if unmarked else "terminal_mark"),
                   exit_ns=last_exit, exit_qty=filled-remaining, exit_notional=exit_notional,
                   remaining_qty=remaining, terminal_signed_qty=d*remaining,
                   terminal_mark_usd=mark, terminal_fee_usd=mark_fee, fee_usd=fee,
                   gross_usd=gross, net_usd=gross-fee-mark_fee, unmarked=unmarked,
                   crossed_gap=b.next_break(fill) <= busy, busy_until_ns=busy)
    frame = pd.DataFrame(rows)
    for name in ("fill_ns", "exit_ns", "busy_until_ns"):
        if rows:
            frame[name] = pd.array([r[name] for r in rows], dtype="Int64")
    return frame


def summarize(rows: pd.DataFrame, *, start_ns: int, end_ns: int,
              block_ns: int = 1800 * NS, draws: int = 2000) -> dict:
    """Block resampling of total P&L / signal count, including zero nonfills."""
    if rows.empty:
        return {"signals": 0, "attempts": 0, "fills": 0, "net_usd": 0., "no_trade_usd": 0.}
    n = len(rows)
    attempts = int(rows.attempted.sum())
    fills = int((rows.entry_qty > EPS).sum())
    partial = int(((rows.entry_qty > EPS) & (rows.entry_qty < rows.requested_qty - EPS)).sum())
    unknown = int(rows.unmarked.sum())
    ans = dict(signals=n, attempts=attempts, fills=fills, fill_rate=fills/attempts if attempts else None,
               partial_fills=partial, busy=int((rows.status == "busy").sum()),
               unmarked=unknown, gaps=int(rows.crossed_gap.sum()), no_trade_usd=0.,
               entry_notional_usd=float(rows.entry_notional.sum()),
               terminal_signed_qty=float(rows.terminal_signed_qty.sum()),
               actual_fee_usd=float(rows.fee_usd.sum()), terminal_fee_usd=float(rows.terminal_fee_usd.sum()),
               exit_notional_usd=float(rows.exit_notional.sum()),
               terminal_mark_usd=float(rows.terminal_mark_usd.sum()),
               terminal_positions=int((rows.remaining_qty > EPS).sum()),
               fill_qty_btc=float(rows.entry_qty.sum()),
               signed_cash_flow_usd=float((rows.direction*(rows.exit_notional-rows.entry_notional)-rows.fee_usd).sum()),
               net_usd=None, net_per_signal_usd=None, net_bps_requested=None, ci_per_signal_usd=None)
    if unknown:
        return ans
    net = float(rows.net_usd.sum())
    denom = rows.requested_notional.sum()
    ans.update(net_usd=net, net_per_signal_usd=net/n,
               net_bps_requested=net/denom*1e4 if denom > 0 else None)
    # Empty blocks are retained. Signal at t is assigned to its originating block.
    count = (end_ns-start_ns+block_ns-1)//block_ns
    if count < 2:
        return ans
    index = ((rows.signal_ns.to_numpy(np.int64)-start_ns)//block_ns).astype(int)
    if np.any((index < 0) | (index >= count)):
        raise ValueError("signal outside bootstrap window")
    total = np.bincount(index, weights=rows.net_usd, minlength=count)
    num = np.bincount(index, minlength=count)
    rng = np.random.default_rng(20261223)
    samples = rng.integers(0, count, size=(draws, count))
    nums = num[samples].sum(axis=1)
    vals = total[samples].sum(axis=1)[nums>0] / nums[nums>0]
    if len(vals):
        ans["ci_per_signal_usd"] = np.quantile(vals, [.025, .975]).tolist()
    ans["blocks"] = int(count)
    return ans
