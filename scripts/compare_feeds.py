"""Cross-check two concurrent recordings of the same market: do they reconstruct the same top of book?

Usage: python scripts/compare_feeds.py --a data/derived/btc_session_a --b data/derived/btc_session_b
For each 1-second grid time in the overlap, compares best bid and ask from the two independent feeds. Agreement is
expected, though the feeds may differ by a few milliseconds of exchange delivery. The output is a small JSON report.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

NS = 1_000_000_000


def _state(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path / "book_states.parquet", columns=["ts_ns", "bid1", "ask1"]).sort_values("ts_ns")


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    lo, hi = max(a.ts_ns.min(), b.ts_ns.min()), min(a.ts_ns.max(), b.ts_ns.max())
    grid = np.arange((lo // NS) * NS, (hi // NS) * NS + 1, NS, dtype=np.int64)
    if len(grid) == 0:
        return {"overlap_seconds": 0}

    def at(s):
        ts = s.ts_ns.to_numpy(np.int64)
        j = np.searchsorted(ts, grid, side="right") - 1
        jc = np.clip(j, 0, len(ts) - 1)
        ok = (j >= 0) & (grid - ts[jc] <= 5 * NS)
        return s.bid1.to_numpy(float)[jc], s.ask1.to_numpy(float)[jc], ok

    ba, aa, oka = at(a)
    bb, ab, okb = at(b)
    both = oka & okb
    same = both & (ba == bb) & (aa == ab)
    return {"overlap_seconds": int(len(grid)), "seconds_both_fresh": int(both.sum()),
            "top_of_book_agreement_share": float(same.sum() / max(both.sum(), 1)),
            "bid_mismatch_seconds": int((both & (ba != bb)).sum()),
            "ask_mismatch_seconds": int((both & (aa != ab)).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", default="results/data_quality/feed_comparison.json")
    a = ap.parse_args()
    rep = compare(_state(Path(a.a)), _state(Path(a.b)))
    rep.update({"feed_a": Path(a.a).name, "feed_b": Path(a.b).name})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
