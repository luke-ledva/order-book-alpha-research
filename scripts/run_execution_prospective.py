"""One-shot A12 replay, quality gates and prospective economics, local only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import subprocess

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from obalpha.execution_v2 import Book, Config, NS, simulate, summarize
from prospective_capture import START, END, FEEDS, WARM, digest, stamp
from replay_frozen import replay_files

DAY=86400*NS
LO=int(START.timestamp())*NS
HI=int(END.timestamp())*NS
MODES=(("aggressive","through"),("passive","through"),("passive","at_touch"),("hybrid","through"))


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def checked_replay(snapshot, out):
    m=json.loads((snapshot/"manifest.json").read_text())
    for key,value in (("start_utc",START),("end_utc",END),("warmup_utc",WARM)):
        if m[key]!=value.isoformat():
            raise ValueError("wrong snapshot interval")
    for feed in FEEDS:
        record=m["feeds"][feed]
        rows=record["files"]
        if record["selected_names"]!=[r["name"] for r in rows] or stamp(Path(record["first_next_segment"]))<END:
            raise ValueError("invalid seal provenance")
        paths=[]
        for row in rows:
            p=snapshot/feed/row["name"]
            if p.parent!=snapshot/feed or not WARM<=stamp(p)<END or p.stat().st_size!=row["bytes"] or digest(p)!=row["sha256"]:
                raise ValueError("invalid snapshot member")
            paths.append(p)
        if not paths or len(set(paths))!=len(paths):
            raise ValueError("empty/duplicate snapshot")
        replay_files(sorted(paths),out/feed)


def daily_book(source, lo, hi):
    fil=[("rx_ns",">=",lo-5*NS),("rx_ns","<",hi)]
    st=pq.read_table(source/"book_states.parquet",filters=fil,
                     columns=["symbol","rx_ns","bid1","ask1","bid1_qty","ask1_qty","bv5","av5","resync"]).to_pandas()
    ev=pq.read_table(source/"events.parquet",filters=fil,columns=["rx_ns"]).to_pandas()
    if set(st.symbol)!={"BTC/USD"}:
        raise ValueError("missing or unexpected book instrument")
    invalid=ev.rx_ns.to_numpy(np.int64)
    # Preserve unresolved invalidity across the daily lookback boundary.
    left=lo-5*NS
    prior_ev=pq.read_table(source/"events.parquet",filters=[("rx_ns","<",left)],columns=["rx_ns"]).column("rx_ns").to_numpy()
    prior_rs=pq.read_table(source/"book_states.parquet",filters=[("rx_ns","<",left),("resync","=",True)],columns=["rx_ns"]).column("rx_ns").to_numpy()
    if len(prior_ev) and (not len(prior_rs) or prior_ev.max()>=prior_rs.max()):
        invalid=np.concatenate([[prior_ev.max()],invalid])
    return st,invalid


def valid_grid(st, invalid, lo, hi):
    b=Book(st,invalid,Config())
    times=np.arange(lo,hi,NS,dtype=np.int64)
    idx=np.fromiter((b.at(t) for t in times),dtype=np.int64,count=len(times))
    return times,idx


def quality(out):
    for feed in FEEDS:
        d=out/feed
        s=json.loads((d/"replay_summary.json").read_text())
        if s["raw_rx_reversals"] or s["rejected"] or s["checksum_verified_books"]!=s["counts"]["book"]:
            raise ValueError("replay integrity gate failed")
        if s["first_book_rx_ns"]>=LO or s["last_book_rx_ns"]<HI-NS:
            raise ValueError("incomplete receipt-clock coverage")
        rs=pq.read_table(d/"book_states.parquet",filters=[("resync","=",True),("rx_ns","<",LO)],columns=["rx_ns"])
        if not len(rs):
            raise ValueError("no pre-window resync")
        # The independently replayed states should already be valid; reject malformed
        # touch values anywhere in the input so no earlier invalid state is lost.
        for batch in pq.ParquetFile(d/"book_states.parquet").iter_batches(
                columns=["bid1","ask1","bid1_qty","ask1_qty"]):
            v=batch.to_pandas().to_numpy(float)
            if not (np.isfinite(v).all() and (v[:,0]>0).all() and
                    (v[:,1]>v[:,0]).all() and (v[:,2:]>0).all()):
                raise ValueError("malformed book touch in replay")
    results=[]
    for lo in range(LO,HI,DAY):
        valid=[]; touches=[]
        for feed in FEEDS:
            st,ev=daily_book(out/feed,lo,lo+DAY)
            _,ix=valid_grid(st,ev,lo,lo+DAY)
            valid.append(ix>=0)
            touches.append(st[["bid1","ask1"]].to_numpy()[np.maximum(ix,0)])
        both=valid[0]&valid[1]
        same=both&(touches[0]==touches[1]).all(axis=1)
        results.append(dict(day_ns=lo,seconds=86400,feed1_fresh=int(valid[0].sum()),
                            feed2_fresh=int(valid[1].sum()),both_fresh=int(both.sum()),same_touch=int(same.sum()),
                            pass_gate=bool(min(valid[0].sum(),valid[1].sum())>=.9*86400)))
    write(out/"quality.json",results)
    if not all(r["pass_gate"] for r in results):
        raise ValueError("daily quality gate failed; no economics")


def day_results(source, lo):
    hi=lo+DAY
    st,ev=daily_book(source,lo,hi)
    times,idx=valid_grid(st,ev,lo,hi)
    ok=idx>=0
    x=st.bv5.to_numpy()[np.maximum(idx,0)]
    y=st.av5.to_numpy()[np.maximum(idx,0)]
    with np.errstate(divide="ignore",invalid="ignore"):
        obi=(x-y)/(x+y)
    mask=ok&np.isfinite(obi)&(x+y>0)&(np.abs(obi)>=.20)
    sig=pd.DataFrame({"t_ns":times[mask],"direction":np.sign(obi[mask]).astype(int)})
    tr=pq.read_table(source/"trades.parquet",filters=[("rx_ns",">=",lo),("rx_ns","<",hi)],
                     columns=["symbol","rx_ns","ts_ns","side","price","qty","snapshot"]).to_pandas()
    if len(tr) and set(tr.symbol)!={"BTC/USD"}:
        raise ValueError("unexpected trade instrument")
    out=[]
    for mode,queue in MODES:
        rows=simulate(st,tr,sig,ev,hi-1,Config(mode=mode,queue=queue))
        for taker,maker in [(10,5),(0,0)]:
            x=rows.copy()
            if not x.empty:
                x["fee_usd"]=(x.entry_notional*np.where(x["mode"]=="aggressive",taker,maker)+x.exit_notional*taker)/1e4
                x["terminal_fee_usd"]=x.terminal_mark_usd*taker/1e4
                x["net_usd"]=x.gross_usd-x.fee_usd-x.terminal_fee_usd
            r=summarize(x,start_ns=lo,end_ns=hi,block_ns=DAY)
            out.append(dict(day_ns=lo,mode=mode,queue=queue,taker_bps=taker,maker_bps=maker,**r))
    return out


def pool(daily):
    result=[]
    for mode,queue in MODES:
        for fee in (10,0):
            rows=[r for r in daily if r["mode"]==mode and r["queue"]==queue and r["taker_bps"]==fee]
            if len(rows)!=7:
                raise ValueError("incomplete daily evaluation")
            n=np.array([r["signals"] for r in rows],dtype=int)
            base=dict(mode=mode,queue=queue,taker_bps=fee,signals=int(n.sum()),days=7,
                      unmarked=sum(r.get("unmarked",0) for r in rows),net_usd=None,net_per_signal_usd=None,ci=None)
            if any(r["net_usd"] is None for r in rows) or not n.sum():
                result.append(base)
                continue
            pnl=np.array([r["net_usd"] for r in rows])
            ids=np.random.default_rng(20261223).integers(0,7,(10000,7))
            den=n[ids].sum(axis=1)
            ratios=pnl[ids].sum(axis=1)[den>0]/den[den>0]
            base.update(net_usd=float(pnl.sum()),net_per_signal_usd=float(pnl.sum()/n.sum()),
                        ci=np.quantile(ratios,[.025,.975]).tolist() if len(ratios) else None)
            result.append(base)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if datetime.now(timezone.utc)<END:
        raise ValueError("prospective data window not ended")
    root=Path(__file__).resolve().parents[1]
    if not all(p.resolve().is_relative_to((root/"data").resolve()) for p in (a.snapshot,a.out)):
        raise ValueError("private snapshot and output must stay under repo data/")
    freeze=json.loads((root/"prospective_freeze.json").read_text())
    if datetime.fromisoformat(freeze["frozen_utc"])>=START:
        raise ValueError("late protocol freeze")
    required={"PROSPECTIVE_DESIGN.md","scripts/prospective_capture.py","scripts/run_execution_prospective.py",
              "scripts/replay_frozen.py","src/obalpha/processing.py","src/obalpha/book.py",
              "src/obalpha/kraken.py","src/obalpha/checksum.py","src/obalpha/execution_v2.py",
              "requirements-lock.txt","tests/test_prospective.py"}
    if set(freeze["sha256"])!=required:
        raise ValueError("incomplete freeze fingerprint set")
    for name,expected in freeze["sha256"].items():
        if digest(root/name)!=expected:
            raise ValueError("frozen code changed: "+name)
    a.out.mkdir(parents=True,exist_ok=False)
    write(a.out/"protocol.json",{"start":START.isoformat(),"end":END.isoformat(),
                                "snapshot_sha256":digest(a.snapshot/"manifest.json"),
                                "freeze_sha256":digest(root/"prospective_freeze.json"),
                                "runtime_commit":subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip(),
                                "design_sha256":digest(root/"PROSPECTIVE_DESIGN.md"),
                                "runner_sha256":digest(Path(__file__)),
                                "engine_sha256":digest(root/"src/obalpha/execution_v2.py")})
    try:
        checked_replay(a.snapshot,a.out)
        quality(a.out)
        daily=[]
        for lo in range(LO,HI,DAY):
            daily.extend(day_results(a.out/FEEDS[0],lo))
            write(a.out/"daily.partial.json",daily)
        write(a.out/"daily.json",daily)
        write(a.out/"pooled.json",pool(daily))
        write(a.out/"status.json",{"status":"complete"})
    except Exception as exc:
        write(a.out/"status.json",{"status":"failed","reason":str(exc)})
        raise


if __name__=="__main__":
    main()
