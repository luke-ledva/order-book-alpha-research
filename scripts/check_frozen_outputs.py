"""Check committed aggregate artifacts; does not use raw exchange data or rerun the holdout."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]/'results/frozen_20261223'


def main():
    h=pd.read_csv(P/'hypothesis_tests.csv')
    m=pd.read_csv(P/'models.csv')
    q=json.loads((P/'data_quality.json').read_text())
    meta=json.loads((P/'protocol.json').read_text())
    s=json.loads((P/'summary.json').read_text())
    assert len(h)==22 and h.groupby('hypothesis').size().to_dict()=={'H1':9,'H2':3,'H3':3,'H4':3,'H5':4}
    pv=h.p.to_numpy(); order=np.argsort(pv); adj=np.minimum(1,np.minimum.accumulate((pv[order]*22/np.arange(1,23))[::-1])[::-1])
    assert np.allclose(h.q_bh.to_numpy()[order],adj)
    assert np.array_equal(h.supported_positive.to_numpy(),(h.q_bh<.1)&(h.rho>0))
    assert h.supported_positive.sum()==16
    assert len(m)==9 and (m.n<=s['split_sizes']['test']).all()
    for horizon in (1,5,30):
        model=m[(m.horizon_s==horizon)&m.model.str.startswith('model3')].iloc[0]
        cal=pd.read_csv(P/f'calibration_{horizon}s.csv')
        assert cal.n.sum()==model.n
    assert q['common_seconds']==s['total_seconds']==(meta['window_ns'][-1]-meta['window_ns'][0])//10**9+1
    assert q['feed1_fresh_seconds']==s['valid_seconds'] and q['gate_pass']
    for feed in (1,2):
        r=json.loads((P/f'replay_feed{feed}.json').read_text())
        assert r['counts']['book']==r['checksum_verified_books'] and r['raw_rx_reversals']==1
        assert sum(r['counts'].values())>0
    assert 'deferred' in meta['h6']
    print('PASS: all 22 hypotheses, BH adjustment, directional support, model/calibration counts, coverage and integrity summaries')


if __name__=='__main__': main()
