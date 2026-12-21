"""Data-quality report for one recorded session: coverage, gaps, checksums, rejects, duplicates, timestamps.

Usage: python scripts/validate_session.py --session data/raw/sessions/<name> [--out results/data_quality]
Writes <out>/<name>.json. Reads raw files, the gap log and the derived replay tables (replays them if missing).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from obalpha.replay import TRUNCATED, replay

NS = 1_000_000_000


def validate(sess: Path, derived_root: Path, depth: int = 10) -> dict:
    raws = sorted(sess.glob("raw_*.jsonl.gz"))
    derived = derived_root / sess.name
    replay(raws, derived, depth)  # always replay, so the report never describes a stale derived table
    books = pd.read_parquet(derived / "book_states.parquet")
    trades = pd.read_parquet(derived / "trades.parquet")
    events = pd.read_parquet(derived / "events.parquet") if (derived / "events.parquet").exists() else pd.DataFrame()

    gaps = []
    gp = sess / "gaps.jsonl"
    if gp.exists() and gp.stat().st_size:
        gaps = [json.loads(x) for x in gp.read_text().splitlines() if x.strip()]
    gap_s = sum((g["end_rx_ns"] - g["start_rx_ns"]) / NS for g in gaps if "end_rx_ns" in g and "start_rx_ns" in g)

    ts = books.ts_ns.to_numpy(np.int64)
    rx = books.rx_ns.to_numpy(np.int64)
    dts = np.diff(ts)
    lat_ms = (rx - ts) / 1e6
    span_s = (rx.max() - rx.min()) / NS if len(rx) else 0.0
    grid_s = int(span_s)
    covered, grid_s = 0, 0
    if len(ts):
        # Count whole seconds on the same inclusive grid for numerator and denominator (fresh share is at most 1).
        sec = np.arange((ts.min() // NS), (ts.max() // NS) + 1)
        grid_s = len(sec)
        j = np.searchsorted(ts, sec * NS, side="right") - 1
        covered = int(((j >= 0) & ((sec * NS - ts[np.clip(j, 0, len(ts) - 1)]) <= 5 * NS)).sum())
    reasons = events.reason.value_counts().to_dict() if "reason" in events and len(events) else {}
    report = {
        "session": sess.name,
        "truncated_raw_files": sorted(set(TRUNCATED)),
        "raw_files": len(raws),
        "wall_span_hours": round(span_s / 3600, 3),
        "book_states": int(len(books)),
        "book_states_checksum_verified": int(books.checksum_checked.sum()) if "checksum_checked" in books else None,
        "invalid_book_events": int((events.kind == "invalid").sum()) if len(events) and "kind" in events else 0,
        "invalid_reasons": reasons,
        "rejected_messages": int((events.kind == "reject").sum()) if len(events) and "kind" in events else 0,
        "exchange_time_decreases": int((dts < 0).sum()),
        "exact_duplicate_book_timestamps": int((dts == 0).sum()),
        "gap_count": len(gaps),
        "gap_seconds_logged": round(gap_s, 3),
        "gap_seconds_share": round(gap_s / span_s, 5) if span_s else None,
        "seconds_with_fresh_book": covered,
        "seconds_in_span": grid_s,
        "fresh_book_share": round(covered / max(grid_s, 1), 5),
        "trades": int(len(trades)),
        "trade_sides": trades.side.value_counts().to_dict() if len(trades) else {},
        "receipt_minus_exchange_ms": {
            "median": float(np.median(lat_ms)) if len(lat_ms) else None,
            "p99": float(np.percentile(lat_ms, 99)) if len(lat_ms) else None,
            "min": float(lat_ms.min()) if len(lat_ms) else None,
        },
        # Independent of gaps.jsonl: silences longer than 5 s in exchange time, e.g. from a process restart.
        "exchange_silences_over_5s": int((dts > 5 * NS).sum()),
        "exchange_silence_seconds_total": round(float(dts[dts > 5 * NS].sum() / NS), 3),
        "exchange_update_gap_ms": {
            "median": float(np.median(dts) / 1e6) if len(dts) else None,
            "p99": float(np.percentile(dts, 99) / 1e6) if len(dts) else None,
        },
    }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", default="results/data_quality")
    ap.add_argument("--derived", default="data/derived")
    a = ap.parse_args()
    rep = validate(Path(a.session), Path(a.derived))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{rep['session']}.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
