"""Deterministic synthetic Kraken-format session, used only for offline tests. It is NOT market data.

Each step builds a full top-10 book around a random-walk midpoint, then sends only the price levels that changed,
with ``qty: 0`` for removals, exactly as Kraken's incremental feed does. Every message carries the correct CRC32
checksum of the resulting top-10 book, so the processing pipeline is exercised end to end without network access.
"""
import json
from decimal import Decimal

import numpy as np
import pandas as pd

from obalpha.checksum import checksum_string, crc32_unsigned

TICK = 0.1


def _book(mid, rng, depth):
    bids = {round(mid - TICK / 2 - TICK * k, 1): round(float(rng.uniform(0.05, 2.0)), 6) for k in range(depth)}
    asks = {round(mid + TICK / 2 + TICK * k, 1): round(float(rng.uniform(0.05, 2.0)), 6) for k in range(depth)}
    return bids, asks


def _checksum(bids, asks):
    a = sorted(asks.items())
    b = sorted(bids.items(), reverse=True)
    dec = lambda x: Decimal(repr(x))  # noqa: E731
    return crc32_unsigned(checksum_string([(dec(p), dec(q)) for p, q in a], [(dec(p), dec(q)) for p, q in b]))


def _ts(ns):
    return pd.Timestamp(ns, unit="ns", tz="UTC").isoformat().replace("+00:00", "Z")


def make_session(n_steps=300, seed=0, start_ns=1_700_000_000_000_000_000, step_ns=250_000_000, depth=10):
    rng = np.random.default_rng(seed)
    mid = 45000.0
    prev_b, prev_a = _book(mid, rng, depth)
    t = start_ns
    msgs = []

    def book_msg(kind, changes_b, changes_a, cs, ts):
        d = {"symbol": "BTC/USD",
             "bids": [{"price": p, "qty": q} for p, q in changes_b],
             "asks": [{"price": p, "qty": q} for p, q in changes_a],
             "timestamp": _ts(ts)}
        if cs is not None:
            d["checksum"] = cs
        return json.dumps({"channel": "book", "type": kind, "data": [d]})

    msgs.append((t, book_msg("snapshot", sorted(prev_b.items(), reverse=True), sorted(prev_a.items()),
                             _checksum(prev_b, prev_a), t)))
    for step in range(1, n_steps):
        t += step_ns
        mid = round((mid + float(rng.normal(0, 0.3))) / TICK) * TICK
        new_b, new_a = _book(mid, rng, depth)
        # Keep ~ a third of the levels unchanged so that updates are realistic.
        for p in list(new_b):
            if p in prev_b and rng.uniform() < 0.6:
                new_b[p] = prev_b[p]
        for p in list(new_a):
            if p in prev_a and rng.uniform() < 0.6:
                new_a[p] = prev_a[p]
        ch_b = [(p, q) for p, q in sorted(new_b.items(), reverse=True) if prev_b.get(p) != q]
        ch_b += [(p, 0.0) for p in prev_b if p not in new_b]
        ch_a = [(p, q) for p, q in sorted(new_a.items()) if prev_a.get(p) != q]
        ch_a += [(p, 0.0) for p in prev_a if p not in new_a]
        msgs.append((t, book_msg("update", ch_b, ch_a, _checksum(new_b, new_a), t)))
        prev_b, prev_a = new_b, new_a
        if rng.uniform() < 0.5:
            side = "buy" if rng.uniform() < 0.5 else "sell"
            msgs.append((t, json.dumps({"channel": "trade", "type": "update", "data": [
                {"symbol": "BTC/USD", "side": side, "qty": round(float(rng.uniform(0.001, 0.2)), 6),
                 "price": mid, "ord_type": "market", "trade_id": step, "timestamp": _ts(t)}]})))
    return msgs
