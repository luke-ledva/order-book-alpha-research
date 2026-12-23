"""Development-only execution evaluation. Hard-coded old training slice.
No holdout data or labels, no downloads. Outputs stay private under data/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from obalpha.execution_v2 import Book, Config, NS, simulate, summarize

START = int(pd.Timestamp("2026-12-21T04:35:00Z").value)
END = int(pd.Timestamp("2026-12-21T10:35:00Z").value)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("data/derived/frozen_feed_1"))
    p.add_argument("--manifest", type=Path, default=Path("data/snapshots/frozen_20261223T153003Z/manifest.json"))
    p.add_argument("--out", type=Path, default=Path("data/execution_development_v2"))
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.source.name != "frozen_feed_1":
        raise ValueError("development uses original primary feed only")
    manifest_hash = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    if manifest_hash != "ec6f162a53d269d248a5851d7cd5c658a236e4d4bfe6b8433fd82a06084ba681":
        raise ValueError("unexpected original snapshot manifest")
    summary = json.loads((a.source/"replay_summary.json").read_text())
    if summary["first_book_rx_ns"] >= START or summary["last_book_rx_ns"] < END:
        raise ValueError("incomplete development window")
    if summary["checksum_verified_books"] != summary["counts"]["book"]:
        raise ValueError("unverified books")
    filters = [("rx_ns", "<=", END)]
    st = pq.read_table(a.source/"book_states.parquet", filters=filters,
                       columns=["symbol","rx_ns","bid1","ask1","bid1_qty","ask1_qty","bv5","av5","resync"]).to_pandas()
    tr = pq.read_table(a.source/"trades.parquet", filters=filters,
                       columns=["symbol","rx_ns","ts_ns","side","price","qty","snapshot"]).to_pandas()
    event = pq.read_table(a.source/"events.parquet", columns=["rx_ns"], filters=filters).to_pandas()
    if set(st.symbol) != {"BTC/USD"} or set(tr.symbol) != {"BTC/USD"}:
        raise ValueError("unexpected instrument")
    invalid = event.rx_ns.to_numpy(np.int64)
    book = Book(st, invalid, Config())
    sig = []
    for t in range(START, END, NS):
        i = book.at(t)
        if i < 0:
            continue
        x, y = st.bv5.iat[i], st.av5.iat[i]
        if not np.isfinite([x,y]).all() or x+y <= 0:
            continue
        obi = (x-y)/(x+y)
        if abs(obi) >= .20:
            sig.append((t, int(np.sign(obi))))
    signals = pd.DataFrame(sig, columns=["t_ns","direction"])
    a.out.mkdir(parents=True)
    protocol = dict(start_ns=START,end_ns=END,signal="sign(OBI5) if abs >= 0.20",
                    scheduled_grid_seconds=(END-START)//NS,signals=len(signals),
                    manifest_sha256=manifest_hash,
                    training_table_hashes={k:hashlib.sha256(pd.util.hash_pandas_object(v,index=False).to_numpy().tobytes()).hexdigest()
                                           for k,v in (("books",st),("trades",tr),("events",event))},
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    source_summary_sha256=hashlib.sha256((a.source/"replay_summary.json").read_bytes()).hexdigest(),
                    design_sha256=hashlib.sha256(Path("EXECUTION_DESIGN.md").read_bytes()).hexdigest(),
                    engine_sha256=hashlib.sha256(Path("src/obalpha/execution_v2.py").read_bytes()).hexdigest(),
                    purpose="exploratory training-only; no holdout; no claims of tradability")
    (a.out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    results=[]
    for mode,queue in [("aggressive","through"),("passive","through"),("passive","at_touch"),("hybrid","through")]:
        for latency in [250,100,500]:
            cfg=Config(mode=mode,queue=queue,latency_ns=latency*1_000_000)
            rows=simulate(st,tr,signals,invalid,END,cfg)
            # Gross paths do not depend on fees; reprice notionals for each scenario.
            for taker,maker in [(10,5),(0,0),(1,1),(5,2),(25,10)]:
                x=rows.copy()
                x["fee_usd"]=(x.entry_notional*np.where(x["mode"]=="aggressive",taker,maker)+x.exit_notional*taker)/1e4
                x["terminal_fee_usd"]=x.terminal_mark_usd*taker/1e4
                x["net_usd"]=x.gross_usd-x.fee_usd-x.terminal_fee_usd
                s=summarize(x,start_ns=START,end_ns=END)
                results.append(dict(mode=mode,queue=queue,latency_ms=latency,taker_bps=taker,maker_bps=maker,**s))
            rows.to_parquet(a.out/f"{mode}_{queue}_{latency}.parquet",index=False)
            (a.out/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
            print(mode,queue,latency,results[-5]["fills"],results[-5]["net_usd"],flush=True)
    pd.DataFrame(results).to_csv(a.out/"summary.csv",index=False)
    print("development evaluation complete",flush=True)


if __name__=="__main__":
    main()
