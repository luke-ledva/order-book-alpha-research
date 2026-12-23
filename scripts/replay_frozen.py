"""Strict, bounded-memory raw replay of a frozen snapshot, without opening research outcomes.

Raw data and per-event Parquet files remain local. One Processor persists across all file boundaries.
On malformed gzip/JSON or manifest mismatch fail closed; staged Parquet output is not a completed replay.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from obalpha.processing import Processor

BOOK = pa.schema([('symbol', pa.string()), ('rx_ns', pa.int64()), ('ts_ns', pa.int64()),
                  ('resync', pa.bool_()), *[(k, pa.float64()) for k in (
                      'bid1','ask1','bid1_qty','ask1_qty','mid','spread','bv1','av1','bv5','av5','bv10','av10')],
                  ('n_bid_levels', pa.int32()), ('n_ask_levels', pa.int32()), ('checksum_checked', pa.bool_())])
TRADE = pa.schema([('symbol',pa.string()),('rx_ns',pa.int64()),('ts_ns',pa.int64()),('side',pa.string()),
                   ('price',pa.float64()),('qty',pa.float64()),('trade_id',pa.int64()),('snapshot',pa.bool_())])
EVENT = pa.schema([('kind',pa.string()),('symbol',pa.string()),('rx_ns',pa.int64()),('ts_ns',pa.int64()),('reason',pa.string())])
SCHEMAS = {'book': BOOK, 'trade': TRADE, 'event': EVENT}
NAMES = {'book':'book_states','trade':'trades','event':'events'}


def replay_files(paths: list[Path], out: Path, batch: int = 50_000) -> dict:
    if out.exists():
        raise FileExistsError(out)
    stage = out.with_name(out.name + '.incomplete')
    stage.mkdir(parents=True)
    proc = Processor(depth=10)
    rows = {k: [] for k in SCHEMAS}
    count = {k: 0 for k in SCHEMAS}
    checks = 0
    first = last = None
    prev_rx = None
    reversals = 0
    writers = {k: pq.ParquetWriter(stage / (NAMES[k] + '.parquet'), s, compression='zstd') for k,s in SCHEMAS.items()}

    def flush(k):
        if rows[k]:
            writers[k].write_table(pa.Table.from_pylist(rows[k], schema=SCHEMAS[k]))
            rows[k].clear()

    try:
        for i,p in enumerate(paths, 1):
            with gzip.open(p, 'rt') as fh:
                for line in fh:
                    o = json.loads(line)
                    rx = o['rx_ns']
                    if not isinstance(rx, int):
                        raise ValueError('noninteger receipt timestamp')
                    if prev_rx is not None and rx < prev_rx:
                        reversals += 1
                    prev_rx = rx
                    for row in proc.handle(o['raw'], rx):
                        kind = row['kind']
                        k = kind if kind in ('book','trade') else 'event' if kind in ('invalid','reject','error') else None
                        if k is None:
                            continue
                        if k == 'book':
                            checks += int(row['checksum_checked'])
                            first = rx if first is None else min(first, rx)
                            last = rx if last is None else max(last, rx)
                        rows[k].append(row)
                        count[k] += 1
                        if len(rows[k]) >= batch:
                            flush(k)
            print(f'{i}/{len(paths)} {p.name}: {count["book"]:,} books', flush=True)
        for k in rows:
            flush(k)
    finally:
        for w in writers.values():
            w.close()
    if not count['book'] or not count['trade']:
        raise ValueError('empty book/trade stream')
    rep = {'raw_files':len(paths),'counts':count,'checksum_verified_books':checks,
           'first_book_rx_ns':first,'last_book_rx_ns':last,'span_hours':(last-first)/3.6e12,
           'raw_rx_reversals':reversals,'duplicate_trades':proc.duplicates,'rejected':proc.rejected}
    (stage/'replay_summary.json').write_text(json.dumps(rep,indent=2)+'\n')
    stage.rename(out)
    return rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--feed', required=True, choices=['btc_feed_1','btc_feed_2'])
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    m = json.loads((a.snapshot/'manifest.json').read_text())
    paths=[]
    for x in m['feeds'][a.feed]['files']:
        if not x['name'].startswith('raw_'):
            continue
        f=a.snapshot/a.feed/x['name']
        with f.open('rb') as fh:
            if hashlib.file_digest(fh, 'sha256').hexdigest() != x['sha256']:
                raise ValueError(f'hash mismatch: {f.name}')
        paths.append(f)
    print(json.dumps(replay_files(sorted(paths),a.out),indent=2),flush=True)


if __name__ == '__main__':
    main()
