"""Rotation and clean shutdown: segments are complete gzip files and no segment is lost or truncated."""
import asyncio
import gzip
import json

from obalpha.collector import Collector, CollectorConfig, FakeWebSocket


def test_rotation_writes_complete_segments(tmp_path):
    cfg = CollectorConfig(symbols=["BTC/USD"], depth=10, out_dir=tmp_path, heartbeat_timeout=0.05,
                          max_backoff=0.05, run_seconds=2.5, rotate_seconds=0.2)
    # Each connection gets an empty script: recv then waits, the heartbeat watchdog fires, and the collector reconnects.
    c = Collector(cfg, connect=lambda *a, **k: FakeWebSocket([]))
    asyncio.run(c.run())
    raws = sorted(tmp_path.glob("raw_*.jsonl.gz"))
    assert len(raws) >= 2
    assert c.n_segments == len(raws)
    for p in raws:  # every segment must decompress to its end without error
        with gzip.open(p, "rt") as fh:
            for line in fh:
                json.loads(line)


def test_planned_rotation_is_not_logged_as_a_gap(tmp_path):
    cfg = CollectorConfig(symbols=["BTC/USD"], depth=10, out_dir=tmp_path, heartbeat_timeout=5,
                          run_seconds=0.3, rotate_seconds=0.05)
    script = [json.dumps({"channel": "heartbeat"})]
    c = Collector(cfg, connect=lambda *a, **k: FakeWebSocket(script * 3))
    asyncio.run(c.run())
    gaps = tmp_path / "gaps.jsonl"
    text = gaps.read_text() if gaps.exists() else ""
    assert "rotate" not in text
