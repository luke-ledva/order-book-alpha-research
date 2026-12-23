"""Run the prespecified analysis on one or more recorded sessions.

Usage:
  python scripts/run_research.py --sessions data/raw/sessions/btc_session_a [more session dirs ...] --out results/btc

Each session is replayed with the production processor and analysed separately (own chronological split). Per-session
tables go to <out>/<session>/, and a cross-session consistency table goes to <out>/pooled_hypothesis_tests.csv.
Raw and derived market data stay under data/ (gitignored).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # same import path the tests use

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from obalpha.pipeline import PipelineConfig, run_pipeline
from obalpha.pooling import pool_hypothesis_tests
from obalpha.replay import replay


def analyse(sess: Path, out: Path, depth: int, B: int) -> dict:
    raws = sorted(sess.glob("raw_*.jsonl.gz"))
    derived = Path("data/derived") / sess.name
    replay(raws, derived, depth)
    states = pd.read_parquet(derived / "book_states.parquet")
    trades = pd.read_parquet(derived / "trades.parquet")
    res = run_pipeline(states, trades, PipelineConfig(B=B))
    out.mkdir(parents=True, exist_ok=True)
    res["hypothesis_tests"].to_csv(out / "hypothesis_tests.csv", index=False)
    res["models"].to_csv(out / "models.csv", index=False)
    res["execution_grid"].to_csv(out / "execution_grid.csv", index=False)
    res["markouts"].to_csv(out / "markouts_by_obi_quintile.csv", index=False)
    res["robustness"].to_csv(out / "robustness.csv", index=False)
    meta = {"split_sizes": res["split_sizes"], "valid_seconds": res["valid_seconds"],
            "total_seconds": res["total_seconds"], "descriptive": res["descriptive"],
            "model3_C": {str(k): v for k, v in res["model3_C"].items()}}
    (out / "summary.json").write_text(json.dumps(meta, indent=2, default=float))
    m = res["models"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, g in m.groupby(m.model.str.split("_").str[0]):
        ax.plot(g.horizon_s, g.accuracy, marker="o", label=name)
    base = m[m.model == "model1_obi5"].set_index("horizon_s").majority_baseline
    ax.plot(base.index, base.values, "k--", label="majority baseline")
    ax.set_xlabel("horizon (s)"); ax.set_ylabel("test directional accuracy"); ax.set_xticks([1, 5, 30])
    ax.legend(); ax.set_title(f"Directional accuracy by horizon: {sess.name}")
    fig.tight_layout(); fig.savefig(out / "accuracy_by_horizon.png", dpi=150); plt.close(fig)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--legacy-execution", action="store_true", help="superseded pilot only; not valid H6 evidence")
    a = ap.parse_args()
    if not a.legacy_execution:
        ap.error("Use run_frozen_research.py for H1–H5; old execution defects are documented in AUDIT.md")
    out_root = Path(a.out)
    per = {}
    for s in a.sessions:
        sess = Path(s)
        print(f"== {sess.name}")
        res = analyse(sess, out_root / sess.name, a.depth, a.B)
        per[sess.name] = res["hypothesis_tests"]
    if len(per) > 1:
        pool_hypothesis_tests(per).to_csv(out_root / "pooled_hypothesis_tests.csv", index=False)
    print(f"Wrote results to {out_root}")


if __name__ == "__main__":
    main()
