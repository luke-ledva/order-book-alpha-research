"""Hand-checked tests for the execution simulator, the OFI definition, and the inference helpers."""
import numpy as np
import pandas as pd
import pytest

from obalpha.execution import ExecConfig, apply_fees, equity_stats, simulate_gross
from obalpha.research import Split, benjamini_hochberg, block_bootstrap, chronological_split

NS = 1_000_000_000


def _book(times_s, bid, ask, bq=1.0, aq=1.0):
    """Book states at the given times (seconds). bid/ask/qty may be callables of time."""
    rows = []
    for t in times_s:
        b = bid(t) if callable(bid) else bid
        a = ask(t) if callable(ask) else ask
        rows.append({"ts_ns": int(t * NS), "bid1": b, "ask1": a, "bid1_qty": bq, "ask1_qty": aq})
    return pd.DataFrame(rows)


def _trades(rows):
    return pd.DataFrame(rows, columns=["ts_ns", "side", "price", "qty"]).astype({"ts_ns": np.int64})


TIMES = np.arange(0, 20.01, 0.25)
CFG = ExecConfig(latency_ns=250_000_000, size=0.01, queue_fill_share=1.0, horizon_s=5, seed=0)


def test_aggressive_long_pays_ask_then_exits_at_bid_after_latency():
    st = _book(TIMES, bid=lambda t: 100.0 if t < 5.5 else 102.0, ask=lambda t: 101.0 if t < 5.5 else 103.0)
    g = simulate_gross(st, _trades([]), np.array([1 * NS]), np.array([1]), CFG, "aggressive")
    assert len(g) == 1
    # Entry: ask at t+0.25 = 1.25 s -> 101. Exit: bid at t+5+0.25 = 6.25 s -> 102.
    assert g.entry.iloc[0] == 101.0 and g.exit.iloc[0] == 102.0
    assert g.gross_bps.iloc[0] == pytest.approx((102 - 101) / 101 * 1e4)


def test_aggressive_short_mirrors_long():
    st = _book(TIMES, bid=lambda t: 100.0 if t < 5.5 else 98.0, ask=lambda t: 101.0 if t < 5.5 else 99.0)
    g = simulate_gross(st, _trades([]), np.array([1 * NS]), np.array([-1]), CFG, "aggressive")
    assert g.entry.iloc[0] == 100.0 and g.exit.iloc[0] == 99.0
    assert g.gross_bps.iloc[0] == pytest.approx((100 - 99) / 100 * 1e4)


def test_aggressive_skips_when_touch_cannot_absorb_size():
    st = _book(TIMES, bid=100.0, ask=101.0, aq=0.001)  # only 0.001 BTC displayed at the ask; size is 0.01
    g = simulate_gross(st, _trades([]), np.array([1 * NS]), np.array([1]), CFG, "aggressive")
    assert g.empty


def test_one_position_at_a_time():
    st = _book(TIMES, bid=100.0, ask=101.0)
    sig = np.array([1 * NS, 2 * NS, 8 * NS])  # the second signal falls inside the first holding period
    g = simulate_gross(st, _trades([]), sig, np.array([1, 1, 1]), CFG, "aggressive")
    assert list(g.signal_ns) == [1 * NS, 8 * NS]


def test_passive_fills_only_on_trade_through_and_exits_after_fill():
    st = _book(TIMES, bid=100.0, ask=101.0)
    # A sell trade at 99.5 (through our bid of 100) at 3 s; the fill must be timed at 3 s and exit at 3 + 5 + 0.25.
    tr = _trades([[int(3 * NS), "sell", 99.5, 0.5]])
    g = simulate_gross(st, tr, np.array([1 * NS]), np.array([1]), CFG, "passive")
    assert len(g) == 1
    assert g.fill_ns.iloc[0] == 3 * NS and g.exit_ns.iloc[0] == int(8.25 * NS)
    assert g.entry.iloc[0] == 100.0


def test_passive_no_fill_without_trade_through():
    st = _book(TIMES, bid=100.0, ask=101.0)
    tr = _trades([[int(3 * NS), "sell", 100.5, 0.5]])  # trades above our bid do not reach us
    assert simulate_gross(st, tr, np.array([1 * NS]), np.array([1]), CFG, "passive").empty


def test_passive_queue_haircut_is_applied():
    st = _book(TIMES, bid=100.0, ask=101.0)
    tr = _trades([[int(3 * NS), "sell", 99.5, 0.5]])
    cfg = ExecConfig(latency_ns=CFG.latency_ns, size=0.01, queue_fill_share=0.0, horizon_s=5, seed=0)
    assert simulate_gross(st, tr, np.array([1 * NS]), np.array([1]), cfg, "passive").empty


def test_fees_are_applied_per_leg_and_net_equals_gross_minus_fees():
    st = _book(TIMES, bid=lambda t: 100.0 if t < 5.5 else 102.0, ask=lambda t: 101.0 if t < 5.5 else 103.0)
    g = simulate_gross(st, _trades([]), np.array([1 * NS]), np.array([1]), CFG, "aggressive")
    net = apply_fees(g, "aggressive", taker_fee=0.001, maker_fee=0.0)
    assert net.fee_bps.iloc[0] == pytest.approx(20.0)  # two taker legs at 10 bp
    assert net.net_bps.iloc[0] == pytest.approx(g.gross_bps.iloc[0] - 20.0)
    gp = simulate_gross(_book(TIMES, bid=100.0, ask=101.0), _trades([[int(3 * NS), "sell", 99.5, 0.5]]),
                        np.array([1 * NS]), np.array([1]), CFG, "passive")
    netp = apply_fees(gp, "passive", taker_fee=0.001, maker_fee=0.0016)
    assert netp.fee_bps.iloc[0] == pytest.approx(26.0)


def test_equity_stats_drawdown():
    net = pd.DataFrame({"net_bps": [10.0, -30.0, 5.0], "gross_bps": [15.0, -25.0, 10.0]})
    s = equity_stats(net)
    assert s["total_net_bps"] == -15.0
    assert s["max_drawdown_bps"] == -30.0


def test_bh_matches_hand_computed_example():
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.20])
    # sorted p: .01,.03,.04,.20 -> raw adj .04,.0533,.0533,.20 -> monotone: .04,.0533,.0533,.20
    assert np.allclose(q, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.20], atol=1e-12)


def test_bootstrap_p_value_distinguishes_signal_from_noise():
    rng = np.random.default_rng(0)
    n = 4000
    blocks = np.arange(n) // 300
    noise = rng.normal(size=n)
    signal = noise + 0.8  # shifted mean -> strong evidence against H0: mean = 0
    _, _, _, p_noise = block_bootstrap(lambda idx: float(np.mean(noise[idx])), n, blocks, B=400, seed=1)
    _, _, _, p_sig = block_bootstrap(lambda idx: float(np.mean(signal[idx])), n, blocks, B=400, seed=1)
    assert p_noise > 0.05 and p_sig < 0.01


def test_split_with_purge_has_no_label_overlap():
    t = np.arange(0, 3000) * NS
    grid = pd.DataFrame({"t_ns": t, "valid": True})
    s = chronological_split(grid)
    tr_max = t[s.train].max()
    va_min, va_max = t[s.val].min(), t[s.val].max()
    te_min = t[s.test].min()
    assert t[s.train].max() + 30 * NS <= va_min  # the last training label (t + 30 s) ends before validation starts
    assert va_min - tr_max >= 30 * NS and te_min - va_max >= 30 * NS


def _state_table(rows):
    df = pd.DataFrame(rows, columns=["ts_ns", "rx_ns", "bid1", "ask1", "bid1_qty", "ask1_qty",
                                     "bv1", "av1", "bv5", "av5", "bv10", "av10"])
    return df


def test_ofi_level1_matches_cont_kukanov_stoikov_by_hand():
    from obalpha.dataset import _state_arrays
    # Bid price rises 100 -> 100.5 with qty 2: the bid term is +q_new = +2. Ask price and qty unchanged: ask term 0.
    # Then bid price unchanged, qty 2 -> 2.5: bid term is q_n - q_{n-1} = +0.5. Ask unchanged: 0.
    rows = [
        [0 * NS, 0, 100.0, 101.0, 3.0, 1.0, 3, 1, 3, 1, 3, 1],
        [1 * NS, 0, 100.5, 101.0, 2.0, 1.0, 2, 1, 2, 1, 2, 1],   # bid up: +q^B_new = +2
        [2 * NS, 0, 100.5, 101.0, 2.5, 1.0, 2.5, 1, 2.5, 1, 2.5, 1],  # same bid price, qty +0.5: +0.5 (bid_term)
    ]
    A = _state_arrays(_state_table(rows))
    e = np.diff(A["cum_ofi"])
    assert e[0] == pytest.approx(2.0)   # bid_term = +2.0, ask unchanged with q_n - q_{n-1} = 0
    assert e[1] == pytest.approx(0.5)


def test_ofi_is_undefined_across_an_over_long_gap():
    from obalpha.dataset import build_grid
    rows = [
        [0 * NS, 0, 100.0, 101.0, 3.0, 1.0, 3, 1, 3, 1, 3, 1],
        [1 * NS, 0, 100.0, 101.0, 3.0, 1.0, 3, 1, 3, 1, 3, 1],
        [20 * NS, 0, 100.0, 101.0, 3.0, 1.0, 3, 1, 3, 1, 3, 1],  # 19 s gap: beyond MAX_AGE
        [21 * NS, 0, 100.0, 101.0, 4.0, 1.0, 4, 1, 4, 1, 4, 1],
    ]
    states = _state_table(rows)
    tr = pd.DataFrame({"ts_ns": pd.Series([], dtype=np.int64), "side": [], "price": [], "qty": []})
    g = build_grid(states, tr, 0, 21 * NS)
    assert np.isnan(g.loc[g.t_ns == 20 * NS, "ofi1"]).all()  # 1 s window spans the gap
    assert np.isfinite(g.loc[g.t_ns == 21 * NS, "ofi1"]).all()  # window 20-21 s is clean
    assert np.isnan(g.loc[g.t_ns == 21 * NS, "ofi5"]).all()  # a 5 s window containing the gap is undefined


def test_pooling_reports_sign_agreement_across_sessions():
    from obalpha.pooling import pool_hypothesis_tests
    a = pd.DataFrame([{"hypothesis": "H1", "signal": "obi5", "horizon_s": 1, "rho": 0.02, "p": 0.01, "metric": "rho"}])
    b = pd.DataFrame([{"hypothesis": "H1", "signal": "obi5", "horizon_s": 1, "rho": -0.01, "p": 0.40, "metric": "rho"}])
    t = pool_hypothesis_tests({"s1": a, "s2": b})
    assert t.sessions.iloc[0] == 2 and t.sessions_positive.iloc[0] == 1
    assert t.sessions_significant_p05.iloc[0] == 1
    assert t.mean_estimate.iloc[0] == pytest.approx(0.005)


def test_execution_signal_set_does_not_depend_on_labels():
    # Regression test: the traded rows must not be filtered by the realised label (look-ahead selection).
    import inspect
    import obalpha.pipeline as pl
    src = inspect.getsource(pl.legacy_execution)
    section = src[src.index("# The traded set must depend"):src.index("p = m3.predict_proba(s3.transform(grid, rows))")]
    assert "direction_rows" not in section and "y5" not in section


def test_markout_sign_convention_for_bid_hit_and_ask_hit():
    from obalpha.markout import markouts
    # Bid 100, ask 101 until 2 s, then the mid falls by 1 (bid 99, ask 100) at 3 s.
    st = _book([0, 1, 2, 3, 4, 5, 6, 7], bid=lambda t: 100.0 if t < 2.5 else 99.0,
               ask=lambda t: 101.0 if t < 2.5 else 100.0)
    for c in ("bv5", "av5"):
        st[c] = 1.0
    tr = _trades([[int(1.5 * NS), "sell", 100.0, 0.1],   # sell into our bid at 100 -> we bought at 100
                  [int(1.6 * NS), "buy", 101.0, 0.1]])   # buy from our ask at 101 -> we sold at 101
    m = markouts(st, tr, 0, 7 * NS, horizons=(5,))
    bid = m[m.kind == "bid_hit"].iloc[0]
    ask = m[m.kind == "ask_hit"].iloc[0]
    # Bid hit: mid at 1.5+5 = 6.5 s is 99.5 (bid 99, ask 100). Mark-out = (99.5 - 100)/100 * 1e4 = -50 bp.
    assert bid["markout5_bps"] == pytest.approx((99.5 - 100.0) / 100.0 * 1e4)
    # Ask hit: mid is 99.5 at 6.6 s, we sold at 101. Mark-out = (101 - 99.5)/101 * 1e4.
    assert ask["markout5_bps"] == pytest.approx((101.0 - 99.5) / 101.0 * 1e4)


def test_bootstrap_refuses_interval_with_too_few_blocks():
    # Regression: a single 5-minute block made every resample identical (CI = point, p at the floor).
    blocks = np.zeros(500, dtype=int)
    pt, lo, hi, p = block_bootstrap(lambda idx: float(np.mean(idx)), 500, blocks, B=200)
    assert np.isnan(lo) and np.isnan(hi) and np.isnan(p)


def test_availability_clock_uses_receipt_time_and_keeps_exchange_time():
    from obalpha.pipeline import availability_clock
    df = pd.DataFrame({"ts_ns": [100, 200], "rx_ns": [150, 260]})
    out = availability_clock(df)
    assert list(out.ts_ns) == [150, 260] and list(out.exch_ts_ns) == [100, 200]


def test_bh_keeps_prespecified_family_when_p_values_missing():
    from obalpha.research import benjamini_hochberg
    import numpy as np
    q=benjamini_hochberg([0.01, np.nan, np.nan], family_size=22)
    assert np.isclose(q[0],.22) and np.isnan(q[1:]).all()
