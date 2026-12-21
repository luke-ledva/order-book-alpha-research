"""Adverse-selection mark-outs for passive fills, the empirical input the market-making model lacks.

For each trade that would hit a resting quote (a sell trade at or below the bid, or a buy trade at or above the ask),
the mark-out at horizon h is the signed midpoint move after the fill, from the fill price's point of view:
    bid-side fill (we bought):  mid(t+h) - fill_price   (negative = we bought just before a drop)
    ask-side fill (we sold):    fill_price - mid(t+h)
Mark-outs are grouped by the order-book imbalance (OBI, depth 5) observed at the last state before the fill. Negative
average mark-outs on the imbalance side that hits our quote are the adverse-selection cost a quote-skew rule would have
to recover. This uses only exchange-reported trades and book states; the fill itself is not assumed to be ours.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NS = 1_000_000_000
HORIZONS_S = (1, 5, 30)


def markouts(states: pd.DataFrame, trades: pd.DataFrame, t_start_ns: int, t_end_ns: int,
             horizons=HORIZONS_S, max_age_ns: int = 5 * NS) -> pd.DataFrame:
    st = states.sort_values("ts_ns").reset_index(drop=True)
    ts = st.ts_ns.to_numpy(np.int64)
    mid = ((st.bid1 + st.ask1) / 2).to_numpy(float)
    obi5 = ((st.bv5 - st.av5) / (st.bv5 + st.av5)).to_numpy(float)
    bid1, ask1 = st.bid1.to_numpy(float), st.ask1.to_numpy(float)

    tr = trades[(trades.ts_ns >= t_start_ns) & (trades.ts_ns <= t_end_ns)].sort_values("ts_ns")
    rows = []
    for t, side, price in zip(tr.ts_ns.to_numpy(np.int64), tr.side.to_numpy(), tr.price.to_numpy(float)):
        i = np.searchsorted(ts, t, side="right") - 1
        if i < 0 or t - ts[i] > max_age_ns:
            continue
        if side == "sell" and price <= bid1[i]:
            kind, fill = "bid_hit", price           # our resting bid is sold into: we bought at the fill price
            sign = 1.0
        elif side == "buy" and price >= ask1[i]:
            kind, fill = "ask_hit", price           # our resting ask is bought from: we sold at the fill price
            sign = -1.0
        else:
            continue
        rec = {"t_ns": t, "kind": kind, "obi5": obi5[i], "fill": fill}
        for h in horizons:
            k = np.searchsorted(ts, t + h * NS, side="right") - 1
            if k < 0 or (t + h * NS - ts[k]) > max_age_ns or ts[k] < t:
                rec[f"markout{h}_bps"] = np.nan
                continue
            # Mark-out sign: positive is good for us. For a bid hit (we bought), good = mid rises after the fill.
            rec[f"markout{h}_bps"] = sign * (mid[k] - fill) / fill * 1e4
        rows.append(rec)
    return pd.DataFrame(rows)


def by_obi_quintile(m: pd.DataFrame, horizons=HORIZONS_S) -> pd.DataFrame:
    """Average mark-out for each side, by quintile of OBI at the fill (quintile 1 = most sell-side imbalance)."""
    if m.empty:
        return pd.DataFrame()
    d = m.dropna(subset=["obi5"]).copy()
    d["quintile"] = pd.qcut(d.obi5.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out = []
    for (kind, q), g in d.groupby(["kind", "quintile"]):
        row = {"kind": kind, "obi_quintile": q, "fills": len(g), "mean_obi5": float(g.obi5.mean())}
        for h in horizons:
            v = g[f"markout{h}_bps"].dropna()
            row[f"mean_markout{h}_bps"] = float(v.mean()) if len(v) else np.nan
        out.append(row)
    return pd.DataFrame(out)
