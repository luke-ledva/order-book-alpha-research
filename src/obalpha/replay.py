"""Offline replay of raw collector files into analysis-ready Parquet tables.

Reads ``raw_*.jsonl.gz`` files in order, runs them through ``Processor`` (the same code the live collector uses), and
writes three Parquet tables: book states, trades, and invalid/reject events. Raw files stay local; only the derived
tables and the gap log are produced from them.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterable, List

import pandas as pd

from .processing import Processor


TRUNCATED: List[str] = []  # files whose gzip stream ended early (still being written, or a crash mid-write)


def iter_raw(paths: Iterable[Path]):
    """Yield (rx_ns, raw_text) in file order. A truncated tail is recorded in TRUNCATED and reading stops there."""
    for p in sorted(paths):
        try:
            with gzip.open(p, "rt") as fh:
                for line in fh:
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:  # a partial final line
                        TRUNCATED.append(str(p))
                        break
                    yield obj["rx_ns"], obj["raw"]
        except (EOFError, OSError):
            TRUNCATED.append(str(p))


def replay(raw_paths: List[Path], out_dir: Path, depth: int = 10) -> dict:
    proc = Processor(depth=depth)
    rows: List[dict] = []
    for rx_ns, text in iter_raw(raw_paths):
        rows.extend(proc.handle(text, rx_ns))
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    books = df[df.kind == "book"].drop(columns=["kind"]).reset_index(drop=True)
    trades = df[df.kind == "trade"].drop(columns=["kind"]).reset_index(drop=True)
    events = df[df.kind.isin(["invalid", "reject", "error"])].reset_index(drop=True)
    books.to_parquet(out_dir / "book_states.parquet", compression="zstd", index=False)
    trades.to_parquet(out_dir / "trades.parquet", compression="zstd", index=False)
    events.to_parquet(out_dir / "events.parquet", compression="zstd", index=False)
    return {"book_states": len(books), "trades": len(trades), "events": len(events),
            "rejected": proc.rejected, "duplicate_trades": proc.duplicates}
