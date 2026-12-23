import gzip
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from fixture_gen import make_session

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from replay_frozen import replay_files
from obalpha.processing import Processor


def test_replay_preserves_state_and_int64_on_file_boundaries(tmp_path):
    messages = make_session(n_steps=30)
    paths = []
    for i, chunk in enumerate((messages[:10],messages[10:])):
        p=tmp_path/f'raw_{i}.jsonl.gz'
        with gzip.open(p,'wt') as f:
            for rx,raw in chunk:
                f.write(json.dumps({'rx_ns':rx,'raw':raw})+'\n')
        paths.append(p)
    expected=Processor()
    records=[r for rx,raw in messages for r in expected.handle(raw,rx) if r['kind']=='book']
    out=tmp_path/'derived'
    replay_files(paths,out,batch=4)
    actual=pq.read_table(out/'book_states.parquet').to_pylist()
    assert actual==[{k:v for k,v in r.items() if k!='kind'} for r in records]


def test_truncated_closed_file_fails_without_ready_output(tmp_path):
    p=tmp_path/'raw_bad.jsonl.gz'
    with gzip.open(p,'wt') as f:
        f.write('{"rx_ns":1,"raw":"{}"}\n')
    p.write_bytes(p.read_bytes()[:-8])
    out=tmp_path/'derived'
    with pytest.raises(EOFError):
        replay_files([p],out)
    assert not out.exists()


def test_chunked_feature_grid_matches_single_grid(tmp_path):
    import numpy as np
    import pandas as pd
    from obalpha.dataset import NS, build_grid, FEATURES
    from run_frozen_research import chunk_grid
    messages=[(rx+123_456_789,raw) for rx,raw in make_session(n_steps=1000)]
    p=tmp_path/'raw_session.jsonl.gz'
    with gzip.open(p,'wt') as f:
        for rx,raw in messages:
            f.write(json.dumps({'rx_ns':rx,'raw':raw})+'\n')
    out=tmp_path/'derived'
    replay_files([p],out,batch=100)
    st=pq.read_table(out/'book_states.parquet').to_pandas()
    tr=pq.read_table(out/'trades.parquet').to_pandas()
    for x in (st,tr):
        x['ts_ns']=x.rx_ns
    start=(int(st.ts_ns.min())//NS+91)*NS
    end=(int(st.ts_ns.max())//NS)*NS
    whole=build_grid(st,tr,int(st.ts_ns.min()),end)
    whole=whole[(whole.t_ns>=start)&(whole.t_ns<=end)].reset_index(drop=True)
    chunked=pd.concat(list(chunk_grid(out,start,end,chunk_seconds=45)),ignore_index=True)
    assert whole.t_ns.equals(chunked.t_ns)
    for col in FEATURES+['ret1','ret5','ret30']:
        assert np.allclose(whole[col],chunked[col],atol=1e-9,equal_nan=True),col
