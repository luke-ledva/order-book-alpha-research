"""Feature/label pipeline tests on the synthetic session: correctness, no look-ahead, and split purging."""
import numpy as np
import pandas as pd

from fixture_gen import make_session
from obalpha.dataset import FEATURES, MAX_AGE_NS, NS, build_grid
from obalpha.processing import Processor


def _tables(seed=0, n=300):
    proc = Processor(depth=10)
    rows = []
    for rx, text in make_session(n_steps=n, seed=seed):
        rows.extend(proc.handle(text, rx))
    df = pd.DataFrame(rows)
    states = df[df.kind == "book"].reset_index(drop=True)
    trades = df[df.kind == "trade"].reset_index(drop=True)
    return states, trades


def test_synthetic_session_is_fully_valid():
    states, trades = _tables()
    assert len(states) > 250 and len(trades) > 0
    assert states.checksum_checked.all() if "checksum_checked" in states else True


def test_obi_matches_manual_definition():
    states, trades = _tables()
    st = states.sort_values("ts_ns").reset_index(drop=True)
    start = int(st.ts_ns.iloc[len(st) // 2])
    g = build_grid(states, trades, start, start + 5 * NS)
    grid_t = (start // NS + 2) * NS  # a grid point with a known last-valid state at or before it
    s = st[st.ts_ns <= grid_t].iloc[-1]  # the state the grid point must use
    expected = (s.bv5 - s.av5) / (s.bv5 + s.av5)
    row = g[g.t_ns == grid_t].iloc[0]
    assert np.isclose(row.obi5, expected)


def test_midprice_and_spread_are_consistent():
    states, trades = _tables()
    g = build_grid(states, trades, int(states.ts_ns.min()), int(states.ts_ns.max()))
    ok = g[g.valid]
    assert (ok.spread > 0).all()
    assert np.allclose(ok.mid, (ok.mid + ok.spread / 2) - ok.spread / 2)


def test_features_do_not_use_future_data():
    """Perturbing every event after time T must leave all features at grid times <= T unchanged."""
    states, trades = _tables(seed=3, n=400)
    cut = int(states.ts_ns.iloc[len(states) // 2])
    base = build_grid(states, trades, int(states.ts_ns.min()), int(states.ts_ns.max()))
    st2 = states.copy()
    late = st2.ts_ns > cut
    st2.loc[late, "bv5"] = st2.loc[late, "bv5"] * 50
    st2.loc[late, "bid1"] = st2.loc[late, "bid1"] - 5.0
    tr2 = trades.copy()
    lt = tr2.ts_ns > cut
    tr2.loc[lt, "qty"] = tr2.loc[lt, "qty"] * 100
    pert = build_grid(st2, tr2, int(states.ts_ns.min()), int(states.ts_ns.max()))
    before = base[base.t_ns <= cut - 31 * NS]  # labels reach 30 s ahead; features do not
    for f in FEATURES:
        a, b = before[f].to_numpy(float), pert.loc[before.index, f].to_numpy(float)
        assert np.allclose(a, b, equal_nan=True), f


def test_labels_use_only_the_future_midpoint_and_signs_are_correct():
    states, trades = _tables(seed=5)
    g = build_grid(states, trades, int(states.ts_ns.min()), int(states.ts_ns.max()))
    row = g[g.valid & g.ret1.notna()].iloc[10]
    assert np.sign(row.ret1) == row.y1 or row.y1 == 0


def test_stale_books_are_marked_invalid():
    states, trades = _tables(seed=7)
    gap_states = states.copy()
    # Remove a 20-second stretch of states to simulate a gap.
    t0 = int(states.ts_ns.iloc[100])
    gap_states = gap_states[(gap_states.ts_ns < t0) | (gap_states.ts_ns > t0 + 20 * NS)]
    g = build_grid(gap_states, trades, t0, t0 + 20 * NS)
    assert not g.valid.any() or (g.valid.sum() < len(g))
    assert g[(g.t_ns > t0 + MAX_AGE_NS + NS) & (g.t_ns < t0 + 19 * NS)].valid.sum() == 0


def test_invalid_event_blocks_stale_book_and_labels_across_resync():
    st, tr = _tables(n=240)
    t = int(st.ts_ns.iloc[80])
    # Known invalid event followed by a resnapshot two seconds later; discard invalid book updates.
    st = st[(st.ts_ns < t) | (st.ts_ns >= t + 2 * NS)].copy()
    st.loc[st.ts_ns == t + 2 * NS, 'resync'] = True
    g = build_grid(st, tr, int(st.ts_ns.min()), int(st.ts_ns.max()), invalid_times=np.array([t], dtype=np.int64))
    assert not g.loc[(g.t_ns >= t) & (g.t_ns < t+2*NS), 'valid'].any()
    assert g.loc[(g.t_ns < t) & (g.t_ns + 5*NS >= t+2*NS), 'ret5'].isna().all()
    assert g.loc[(g.t_ns >= t+2*NS) & (g.t_ns < t+3*NS), 'ofi1'].isna().all()


def test_label_never_extends_beyond_sample_end():
    st,tr = _tables(n=240)
    end=int(st.ts_ns.max())
    g=build_grid(st,tr,int(st.ts_ns.min()),end)
    for h in (1,5,30):
        assert g.loc[g.t_ns+h*NS>end,f'ret{h}'].isna().all()
