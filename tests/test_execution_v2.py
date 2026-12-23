import numpy as np
import pandas as pd
import pytest

from obalpha.execution_v2 import Config, NS, simulate, summarize


def setup(book_rows, trade_rows=(), signal_rows=((1, 1),)):
    book = pd.DataFrame(book_rows, columns=["rx_ns","bid1","ask1","bid1_qty","ask1_qty","resync"])
    book.rx_ns = (book.rx_ns * NS).astype("int64")
    trades = pd.DataFrame(trade_rows, columns=["rx_ns","ts_ns","side","price","qty","snapshot"])
    for c in ("rx_ns","ts_ns"):
        trades[c] = (trades[c]*NS).astype("int64")
    signals = pd.DataFrame(signal_rows, columns=["t_ns","direction"])
    signals.t_ns = (signals.t_ns*NS).astype("int64")
    return book,trades,signals


def run(book, trades=(), signals=((1,1),), invalid=(), end=10, **kw):
    a,b,c = setup(book,trades,signals)
    return simulate(a,b,c,np.asarray(invalid,dtype=np.int64)*NS,int(end*NS),Config(**kw))


def test_passive_cannot_fill_before_activation_or_old_exchange_trade():
    r = run([(0,100,101,1,1,True),(2,100,101,1,1,False),(7,100,101,1,1,False)],
            [(1.1,1.05,"sell",99,1,False),(1.4,1.1,"sell",99,1,False),
             (1.5,1.4,"sell",100,1,False),(2.1,2.0,"sell",99,1,False)],
            mode="passive")
    assert r.fill_ns[0] == int(2.1*NS)
    assert r.exit_ns[0] == int(7.35*NS)


def test_entry_not_conditioned_on_future_exit():
    r=run([(0,100,101,1,1,True),(2,100,101,1,1,False),
           (6,100,101,.003,1,False),(8,99,100,.002,1,False)],
          signals=((1,1),(3,-1),(9,-1)),end=10)
    assert r.entry_qty[0] == .01
    assert r.exit_qty[0] == pytest.approx(.005)
    assert r.remaining_qty[0] == pytest.approx(.005)
    assert r.unmarked[0]
    assert r.status.tolist() == ["unmarked","busy","busy"]
    assert summarize(r,start_ns=0,end_ns=10*NS)["net_usd"] is None


def test_partial_entry_exit_and_actual_fees():
    r=run([(0,100,101,1,.008,True),(2,100,101,1,.008,False),
           (6,102,103,.003,1,False),(7,103,104,.006,1,False)])
    a=r.iloc[0]
    assert a.entry_qty == pytest.approx(.008)
    assert a.exit_qty == pytest.approx(.008)
    assert a.exit_notional == pytest.approx(.003*102+.005*103)
    assert a.fee_usd == pytest.approx((a.entry_notional+a.exit_notional)*.001)
    assert a.net_usd == pytest.approx(a.exit_notional-a.entry_notional-a.fee_usd)


def test_resting_order_blocks_other_signals_until_expiry():
    r=run([(0,100,101,1,1,True),(4,100,101,1,1,False),(8,100,101,1,1,False)],
          signals=((1,1),(2,1),(7,1)),mode="passive")
    assert r.status.tolist()==["expired","busy","expired"]


def test_passive_gap_cancel_and_no_snapshot_fills():
    r=run([(0,100,101,1,1,True),(4,100,101,1,1,True)],
          [(1.5,1.4,"sell",99,1,True),(4.1,4,"sell",99,1,False)],
          invalid=(3,), mode="passive")
    assert r.status[0]=="gap_cancel"
    assert r.entry_qty[0]==0


def test_invalid_book_blocks_entry_until_resync():
    r=run([(0,100,101,1,1,True),(3,100,101,1,1,False),(4,100,101,1,1,True)],
          invalid=(2,), signals=((3,1),(4,1)), end=6)
    assert r.status.tolist()==["invalid_signal","terminal_mark"]
    assert r.remaining_qty[1]==.01


def test_post_only_cross_rejected():
    r=run([(0,100,101,1,1,True),(1.1,98,99,1,1,False)],mode="passive")
    assert r.status[0]=="post_only_reject"


def test_at_touch_requires_queue_consumption():
    r=run([(0,100,101,.02,1,True),(3,100,101,1,1,False),(8,100,101,1,1,False)],
          [(2,1.9,"sell",100,.01,False),(3,2.9,"sell",100,.015,False)],
          mode="passive",queue="at_touch")
    assert r.entry_qty[0]==pytest.approx(.005)
    assert r.fill_ns[0]==3*NS


def test_short_and_terminal_mark_are_distinct_from_real_exit():
    r=run([(0,100,101,1,1,True),(3,98,99,1,1,False)],
          signals=((1,-1),),end=4)
    a=r.iloc[0]
    assert a.exit_qty==0
    assert a.terminal_signed_qty==-.01
    assert a.gross_usd==pytest.approx(.01)
    assert a.status=="terminal_mark"


def test_no_stale_terminal_liquidation():
    r=run([(0,100,101,1,1,True)],end=10)
    assert r.unmarked[0]
    assert np.isnan(r.net_usd[0])


def test_nonmonotone_clock_rejected():
    with pytest.raises(ValueError,match="nonmonotonic"):
        run([(2,100,101,1,1,True),(0,100,101,1,1,False)])


def test_no_lookahead_signal_outcomes_and_block_accounting():
    r=run([(0,100,101,1,1,True),(5,100,101,1,1,False),(9,100,101,1,1,False)],
          signals=((1,1),(2,1),(8,1)),end=10)
    s=summarize(r,start_ns=0,end_ns=10*NS,block_ns=5*NS)
    assert s["signals"]==3 and s["busy"]==1
    assert s["net_per_signal_usd"]==pytest.approx(r.net_usd.sum()/3)
    assert len(s["ci_per_signal_usd"])==2


def test_identical_touch_updates_do_not_invent_exit_liquidity():
    r=run([(0,100,101,.003,1,True),(6,100,101,.003,1,False),
           (7,100,101,.003,2,False),(8,100,101,.005,2,False),
           (9,100,101,.005,3,False)],end=10)
    assert r.exit_qty[0]==pytest.approx(.005)
    assert r.remaining_qty[0]==pytest.approx(.005)
    assert r.unmarked[0]


def test_liquidity_ledger_preserves_consumption_across_orders():
    r=run([(0,100,101,.02,.01,True),(2,100,101,.02,.01,False),
           (6,100,101,.02,.01,False),(8,100,101,.02,.01,False)],
          signals=((1,1),(7,1)))
    assert r.entry_qty[0]==.01
    assert r.status[1]=="no_touch_liquidity"


def test_nullable_timestamp_is_exact_at_epoch_scale():
    st,tr,sig=setup([(0,100,101,1,1,True),(5,100,101,1,1,False)],
                    signal_rows=((1,1),(2,1)))
    epoch=1797827700000000123
    st.rx_ns+=epoch
    tr.rx_ns+=epoch
    tr.ts_ns+=epoch
    sig.t_ns+=epoch
    r=simulate(st,tr,sig,[],epoch+10*NS,Config())
    assert r.fill_ns[0]==epoch+NS+250_000_000
    assert str(r.fill_ns.dtype)=="Int64"
    assert pd.isna(r.fill_ns[1])


def test_observed_decrease_reduces_remaining_touch_budget():
    from obalpha.execution_v2 import Book, TouchLedger
    st,_,_=setup([(0,100,101,.010,1,True),(1,100,101,.009,1,False)])
    ledger=TouchLedger(Book(st,[],Config()))
    assert ledger.take(0,-1,.003)[1]==pytest.approx(.003)
    assert ledger.available(1,-1)[1]==pytest.approx(.006)
