from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prospective_capture import sealed_selection
from run_execution_prospective import MODES, pool


def test_selection_requires_following_segment():
    a=Path("raw_20261223T230000Z_000.jsonl.gz")
    b=Path("raw_20261230T230000Z_000.jsonl.gz")
    c=Path("raw_20261231T000001Z_000.jsonl.gz")
    with pytest.raises(ValueError):
        sealed_selection([a,b])
    assert sealed_selection([a,b,c])==[a,b]


def test_pool_retains_zero_signal_days_and_blocks_unmarked():
    rows=[]
    for mode,queue in MODES:
        for fee in (10,0):
            for day in range(7):
                rows.append(dict(mode=mode,queue=queue,taker_bps=fee,signals=0 if day==2 else 2,
                                 net_usd=None if day==1 and fee==10 else 0 if day==2 else 2,
                                 unmarked=int(day==1 and fee==10)))
    out=pool(rows)
    assert out[0]["net_usd"] is None
    assert out[1]["net_per_signal_usd"]==1
    assert out[1]["ci"]==[1,1]


def test_prior_invalid_state_is_preserved(tmp_path):
    import pandas as pd
    from run_execution_prospective import NS, daily_book, valid_grid
    # Earlier error followed by non-resync rows must not disappear at the 5s boundary.
    lo=20*NS
    pd.DataFrame({"symbol":["BTC/USD"]*3,"rx_ns":[NS,18*NS,21*NS],
                  "bid1":[100.]*3,"ask1":[101.]*3,"bid1_qty":[1.]*3,"ask1_qty":[1.]*3,
                  "bv5":[1.]*3,"av5":[1.]*3,"resync":[True,False,True]}).to_parquet(tmp_path/"book_states.parquet")
    pd.DataFrame({"rx_ns":[10*NS]}).to_parquet(tmp_path/"events.parquet")
    st,ev=daily_book(tmp_path,lo,22*NS)
    _,idx=valid_grid(st,ev,lo,22*NS)
    assert idx[0]==-1 and idx[1]>=0
