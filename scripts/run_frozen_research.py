"""Post-pilot chronological holdout predictive study: H1–H5 only, primary feed once.

The time window is frozen from receipt-time metadata, not returns. No economic H6 results are produced.
Chunked feature generation keeps the last 70 seconds of context and 30 seconds of label lookahead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from obalpha.dataset import NS, build_grid
from obalpha.pipeline import PipelineConfig, run_grid_research

START_NS = int(pd.Timestamp('2026-12-21T04:35:00Z').value)  # after the entire pilot hour


def frozen_bounds(a: Path, b: Path) -> tuple[int,int]:
    m = [json.loads((p/'replay_summary.json').read_text()) for p in (a,b)]
    end = min(x['last_book_rx_ns'] for x in m) // NS * NS
    if any(x['checksum_verified_books'] != x['counts']['book'] for x in m):
        raise ValueError('unverified book states in replay; inspect quality report first')
    return START_NS, end


def clock_anomalies(source: Path) -> list[int]:
    """Find nonmonotone receipt samples; no prices or returns are read for the quality rule."""
    m=json.loads((source/'replay_summary.json').read_text())
    a=pq.read_table(source/'book_states.parquet',columns=['rx_ns']).column('rx_ns').to_numpy()
    ix=np.flatnonzero(np.diff(a)<0)
    if len(ix)!=m['raw_rx_reversals']:
        raise ValueError('raw clock reversals not fully located in book receipts; investigate before inference')
    return [int(a[i]) for i in ix]


def chunk_grid(source: Path, start: int, end: int, chunk_seconds: int=3600, anomalies: list[int] | None=None):
    bp, tp, ep = (source/n for n in ('book_states.parquet','trades.parquet','events.parquet'))
    invalid = pq.read_table(ep,columns=['rx_ns']).column('rx_ns').to_numpy().astype(np.int64)
    observed_end = json.loads((source/'replay_summary.json').read_text())['last_book_rx_ns']
    resync = pq.read_table(bp, columns=['rx_ns'], filters=[('resync','=',True)]).column('rx_ns').to_numpy()
    if not len(resync):
        raise ValueError('no book snapshot in replay')
    for lo in range(start,end+1,chunk_seconds*NS):
        hi = min(end,lo+(chunk_seconds-1)*NS)
        left = lo - 70*NS
        right = min(end,hi+30*NS)
        fil = [('rx_ns','>=',left),('rx_ns','<=',right)]
        st=pq.read_table(bp,filters=fil).to_pandas()
        tr=pq.read_table(tp,filters=fil).to_pandas()
        if len(st)<2:
            raise ValueError(f'book gap spanning chunk {lo}; inspect before inference')
        for frame in (st,tr):
            frame['ts_ns']=frame['rx_ns']
        prior=resync[resync<=left]
        if not len(prior):
            # All research starts after the pilot hour, so this should never occur for the frozen study.
            raise ValueError('no resync prior to lookback context')
        g=build_grid(st,tr,left,right,invalid_times=invalid,prior_resync_ns=int(prior[-1]),observed_end_ns=observed_end)
        # Exclude +/-120 seconds around a receipt reversal (beyond the 60s feature and 30s label horizons).
        for t in anomalies or []:
            mask=(g.t_ns>=t-120*NS)&(g.t_ns<=t+120*NS)
            g.loc[mask, g.columns.difference(['t_ns','valid'])]=np.nan
            g.loc[mask,'valid']=False
        yield g[(g.t_ns>=lo)&(g.t_ns<=hi)].copy()
        print('feature chunk complete',pd.Timestamp(hi,unit='ns',tz='UTC').isoformat(),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--primary',type=Path,required=True)
    p.add_argument('--secondary',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    start,end=frozen_bounds(a.primary,a.secondary)
    anomalies={'primary':clock_anomalies(a.primary),'secondary':clock_anomalies(a.secondary)}
    if end<=start:
        raise ValueError('empty frozen research window')
    boundaries=[start,start+int(.6*(end-start)),start+int(.8*(end-start)),end]
    meta={'window_ns':boundaries,'window_utc':[pd.Timestamp(x,unit='ns',tz='UTC').isoformat() for x in boundaries],
          'primary_feed':'btc_feed_1','secondary_feed':'quality only, same market, not independent',
          'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
          'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          'clock_anomalies_ns':anomalies,'clock_exclusion_seconds_each_side':120,
          'replay_summaries_sha256':{k:hashlib.sha256((v/'replay_summary.json').read_bytes()).hexdigest() for k,v in (('primary',a.primary),('secondary',a.secondary))},
          'bootstrap_resamples':1000,'h6':'deferred due execution audit defects'}
    if subprocess.check_output(['git','status','--porcelain'],text=True).strip():
        raise RuntimeError('commit code and protocol before evaluating')
    a.out.mkdir(parents=True)
    (a.out/'protocol.json').write_text(json.dumps(meta,indent=2)+'\n')
    g=pd.concat(list(chunk_grid(a.primary,start,end,anomalies=anomalies['primary'])),ignore_index=True)
    assert g.t_ns.is_unique and g.t_ns.is_monotonic_increasing
    assert len(g)==(end-start)//NS+1
    print('starting frozen H1-H5',flush=True)
    r=run_grid_research(g,PipelineConfig(B=1000),(start,end))
    for k in ('hypothesis_tests','models','robustness'):
        r[k].to_csv(a.out/(k+'.csv'),index=False)
    for horizon,table in r['calibration'].items():
        table.to_csv(a.out/f'calibration_{horizon}s.csv',index=False)
    summary={k:r[k] for k in ('split_sizes','valid_seconds','total_seconds','descriptive','model3_C')}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2,default=float)+'\n')
    print('H1-H5 COMPLETE',flush=True)


if __name__=='__main__':
    main()
