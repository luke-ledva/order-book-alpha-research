"""End-to-end pipeline on the synthetic session: it must run, produce every prespecified test, and respect splits."""
import numpy as np
import pandas as pd

from fixture_gen import make_session
from obalpha.pipeline import PipelineConfig, run_pipeline
from obalpha.processing import Processor
from obalpha.research import chronological_split
from obalpha.dataset import build_grid


def _tables(seed=1, n=6000):  # 6000 steps x 0.25 s = 25 min, enough for 60/20/20 with a 30 s purge
    proc = Processor(depth=10)
    rows = []
    for rx, text in make_session(n_steps=n, seed=seed):
        rows.extend(proc.handle(text, rx))
    df = pd.DataFrame(rows)
    return df[df.kind == "book"].reset_index(drop=True), df[df.kind == "trade"].reset_index(drop=True)


def test_splits_are_chronological_and_purged():
    states, trades = _tables()
    grid = build_grid(states, trades, int(states.ts_ns.min()), int(states.ts_ns.max()))
    s = chronological_split(grid)
    t = grid.loc[s.train, "t_ns"].max(), grid.loc[s.val, "t_ns"].min(), grid.loc[s.val, "t_ns"].max(), grid.loc[s.test, "t_ns"].min()
    assert t[0] < t[1] and t[2] < t[3]
    assert len(set(s.train) & set(s.test)) == 0 and len(set(s.val) & set(s.test)) == 0


def test_pipeline_runs_and_reports_every_prespecified_test(monkeypatch):
    # The 25-minute synthetic session has only 5 blocks, below the production minimum, so the guard would (correctly)
    # withhold every interval. Lower the minimum here to test the plumbing; the guard itself is tested separately.
    from obalpha import research
    monkeypatch.setattr(research, "MIN_BLOCKS", 2)
    monkeypatch.setattr(research, "BLOCK_NS", 30 * 1_000_000_000)  # 30 s blocks so the short test session has several
    states, trades = _tables()
    out = run_pipeline(states, trades, PipelineConfig(B=200))
    fam = out["hypothesis_tests"]
    assert set(fam.hypothesis) == {"H1", "H2", "H3", "H4", "H5"}
    assert (fam.hypothesis == "H1").sum() == 9
    assert "q_bh" in fam and fam.q_bh.notna().any()
    assert len(out["execution_grid"]) == 7 * 4 * 4  # 7 execution variants x 4 taker x 4 maker fee levels
    assert set(out["models"].model.str.split("_").str[0]) >= {"model1", "model2", "model3"}
