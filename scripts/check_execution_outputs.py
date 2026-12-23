"""Verify published aggregate shape, provenance and fee identities offline."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


def main():
    root=Path(__file__).resolve().parents[1]
    path=root/"results/execution_development"
    p=json.loads((path/"protocol.json").read_text())
    for key,file in [("engine_sha256","src/obalpha/execution_v2.py"),
                     ("design_sha256","EXECUTION_DESIGN.md"),
                     ("runner_sha256","scripts/run_execution_development.py")]:
        assert hashlib.sha256((root/file).read_bytes()).hexdigest()==p[key], key
    a=pd.read_csv(path/"summary.csv")
    keys=["mode","queue","latency_ms","taker_bps","maker_bps"]
    assert len(a)==60 and not a.duplicated(keys).any()
    assert (a.signals==p["signals"]).all()
    assert ((a.fills<=a.attempts)&(a.attempts<=a.signals)&(a.partial_fills<=a.fills)).all()
    assert np.allclose(a.fill_rate,a.fills/a.attempts)
    assert (a.unmarked==0).all()
    assert (a.no_trade_usd==0).all()
    assert np.allclose(a.net_per_signal_usd,a.net_usd/a.signals)
    assert (a[a.taker_bps>0].net_usd<0).all()
    for _,g in a.groupby(["mode","queue","latency_ms"]):
        assert len(g)==5 and g.fills.nunique()==1 and g.entry_notional_usd.nunique()==1
        zero=g[g.taker_bps==0].iloc[0]
        assert np.allclose(g.net_usd+g.actual_fee_usd+g.terminal_fee_usd,zero.net_usd)
    print("PASS: 60 execution development scenarios, code hashes and aggregate fee identities")


if __name__=="__main__":
    main()
