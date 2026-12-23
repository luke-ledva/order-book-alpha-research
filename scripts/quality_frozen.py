"""Outcome-free data quality gate for the frozen replay feeds (no feature or return tests)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from run_frozen_research import NS, frozen_bounds, clock_anomalies


def coverage_and_match(a: Path,b: Path) -> dict:
    start,end=frozen_bounds(a,b)
    src=[a,b]
    anomalies=[clock_anomalies(p) for p in src]
    metadata=[]
    for p in src:
        bp=p/'book_states.parquet'
        rs=pq.read_table(bp,columns=['rx_ns'],filters=[('resync','=',True)]).column('rx_ns').to_numpy()
        inv=np.sort(pq.read_table(p/'events.parquet',columns=['rx_ns']).column('rx_ns').to_numpy().astype(np.int64))
        metadata.append((rs,inv))
    n=fresh_a=fresh_b=both=same=0
    for lo in range(start,end+1,3600*NS):
        hi=min(end,lo+3599*NS)
        grid=np.arange(lo,hi+1,NS,dtype=np.int64)
        pair=[]
        for p,(rs,inv),anom in zip(src,metadata,anomalies):
            tab=pq.read_table(p/'book_states.parquet',columns=['rx_ns','bid1','ask1'],
                              filters=[('rx_ns','>=',lo-5*NS),('rx_ns','<=',hi)]).to_pandas().sort_values('rx_ns',kind='stable')
            ts=tab.rx_ns.to_numpy(np.int64)
            if not len(ts):
                pair.append((np.zeros(len(grid)),np.zeros(len(grid)),np.zeros(len(grid),bool)))
                continue
            ix=np.searchsorted(ts,grid,side='right')-1
            jc=np.maximum(ix,0)
            ok=(ix>=0)&(grid-ts[jc]<=5*NS)
            ri=np.searchsorted(rs,grid,side='right')-1
            if len(inv):
                ii=np.searchsorted(inv,grid,side='right')-1
                ok&=(ii<0)|((ri>=0)&(rs[np.maximum(ri,0)]>inv[np.maximum(ii,0)]))
            for t in anom:
                ok&=(np.abs(grid-t)>120*NS)
            pair.append((tab.bid1.to_numpy()[jc],tab.ask1.to_numpy()[jc],ok))
        aa,ab,okay=pair[0]; ba,bb,okb=pair[1]
        common=okay&okb
        n+=len(grid); fresh_a+=int(okay.sum()); fresh_b+=int(okb.sum()); both+=int(common.sum()); same+=int((common&(aa==ba)&(ab==bb)).sum())
    return {'common_seconds':n,'feed1_fresh_seconds':fresh_a,'feed2_fresh_seconds':fresh_b,'both_fresh_seconds':both,
            'same_top_of_book_seconds':same,'feed1_fresh_share':fresh_a/n,'feed2_fresh_share':fresh_b/n,
            'agreement_when_both_fresh':same/max(both,1),'clock_anomalies_ns':anomalies,
            'note':'Receipt-clock check of two concurrent connections; delivery latency can differ. Not independent observations.',
            'gate_pass':min(fresh_a,fresh_b)/n>=.90}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--primary',type=Path,required=True); p.add_argument('--secondary',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); r=coverage_and_match(a.primary,a.secondary); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(r,indent=2)+'\n'); print(json.dumps(r,indent=2),flush=True)
    if not r['gate_pass']:
        raise SystemExit('Data quality below frozen 90% fresh receipt-clock coverage requirement; no evaluation.')

if __name__=='__main__': main()
