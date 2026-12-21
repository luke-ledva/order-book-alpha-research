"""Offline tests of collection, validation and resynchronisation. No network access is used."""
import asyncio
import gzip
import json
from decimal import Decimal as D
from pathlib import Path

import pytest

from obalpha.collector import Collector, CollectorConfig, FakeWebSocket, subscribe_messages
from obalpha.processing import Processor
from obalpha.replay import replay
from obalpha.checksum import checksum_string, crc32_unsigned

FIX = Path(__file__).parent / "fixtures"


def _num(x):
    # Kraken sends prices and quantities as JSON numbers, never strings.
    return float(x)


def snapshot_msg(bids, asks, checksum=None, ts="2026-01-01T00:00:00.000001Z"):
    d = {"symbol": "BTC/USD", "bids": [{"price": _num(p), "qty": _num(q)} for p, q in bids],
         "asks": [{"price": _num(p), "qty": _num(q)} for p, q in asks], "timestamp": ts}
    if checksum is not None:
        d["checksum"] = checksum
    return json.dumps({"channel": "book", "type": "snapshot", "data": [d]})


def update_msg(bids, asks, checksum=None, ts="2026-01-01T00:00:01.000001Z"):
    d = {"symbol": "BTC/USD", "bids": [{"price": _num(p), "qty": _num(q)} for p, q in bids],
         "asks": [{"price": _num(p), "qty": _num(q)} for p, q in asks], "timestamp": ts}
    if checksum is not None:
        d["checksum"] = checksum
    return json.dumps({"channel": "book", "type": "update", "data": [d]})


def test_subscribe_messages_schema():
    book, trade = [json.loads(m) for m in subscribe_messages(["BTC/USD"], 10)]
    assert book["params"] == {"channel": "book", "symbol": ["BTC/USD"], "depth": 10, "snapshot": True}
    assert trade["params"]["channel"] == "trade"


def test_valid_snapshot_then_update_produces_book_records():
    p = Processor(depth=10)
    recs = p.handle(snapshot_msg([["99", "1.0"]], [["101", "2.0"]]), rx_ns=1)
    assert recs[0]["kind"] == "book" and recs[0]["mid"] == 100.0 and recs[0]["spread"] == 2.0
    recs = p.handle(update_msg([["99.5", "3.0"]], []), rx_ns=2)
    assert recs[0]["kind"] == "book" and recs[0]["bid1"] == 99.5


def test_invalid_checksum_emits_invalid_and_refuses_updates_until_resync():
    p = Processor(depth=10)
    recs = p.handle(snapshot_msg([["99", "1.0"]], [["101", "2.0"]], checksum=1), rx_ns=1)
    assert recs[0]["kind"] == "invalid" and "checksum" in recs[0]["reason"]
    recs = p.handle(update_msg([["99", "5"]], []), rx_ns=2)
    assert recs[0]["kind"] == "invalid" and "resynchronise" in recs[0]["reason"]
    recs = p.handle(snapshot_msg([["99", "1.0"]], [["101", "2.0"]]), rx_ns=3)
    assert recs[0]["kind"] == "book" and recs[0]["resync"] is True


def test_malformed_json_and_bad_schema_are_rejected_not_partly_applied():
    p = Processor(depth=10)
    assert p.handle("{not json", rx_ns=1)[0]["kind"] == "reject"
    bad = json.dumps({"channel": "book", "type": "snapshot", "data": [{"symbol": "BTC/USD", "bids": [{"price": -1, "qty": 1}], "asks": []}]})
    assert p.handle(bad, rx_ns=2)[0]["kind"] == "reject"
    assert p.rejected == 2


def test_duplicate_trades_are_dropped_by_trade_id():
    p = Processor(depth=10)
    msg = json.dumps({"channel": "trade", "type": "update", "data": [
        {"symbol": "BTC/USD", "side": "buy", "qty": 0.1, "price": 100.0, "ord_type": "market", "trade_id": 7,
         "timestamp": "2026-01-01T00:00:02.000000Z"}]})
    assert len(p.handle(msg, rx_ns=1)) == 1
    assert p.handle(msg, rx_ns=2) == []
    assert p.duplicates == 1


def test_heartbeat_and_subscribe_ack_are_non_data():
    p = Processor(depth=10)
    assert p.handle(json.dumps({"channel": "heartbeat"}), rx_ns=1)[0]["kind"] == "heartbeat"
    ack = json.dumps({"method": "subscribe", "success": False, "error": "bad symbol"})
    assert p.handle(ack, rx_ns=2)[0]["kind"] == "error"


def test_collector_records_gap_and_resynchronises_on_fake_socket(tmp_path):
    """Scripted session: snapshot, a corrupt update (checksum fails), then a fresh snapshot. The gap must be logged."""
    good = snapshot_msg([["99", "1.0"]], [["101", "2.0"]])
    bad_update = update_msg([["99", "1"]], [], checksum=5)
    fresh = snapshot_msg([["99.5", "1.0"]], [["101", "2.0"]])
    # The first connection ends on the invalid book; the second connection receives the fresh snapshot.
    scripts = iter([[good, bad_update], [fresh]])

    class Conn(FakeWebSocket):
        def __init__(self, url, open_timeout=None):
            super().__init__(next(scripts))

    cfg = CollectorConfig(symbols=["BTC/USD"], depth=10, out_dir=tmp_path, heartbeat_timeout=0.5,
                          max_backoff=0.01, run_seconds=1.0)
    c = Collector(cfg, connect=Conn)
    asyncio.run(c.run())
    gaps = [json.loads(x) for x in (tmp_path / "gaps.jsonl").read_text().splitlines()]
    assert gaps and gaps[0]["end_rx_ns"] > gaps[0]["start_rx_ns"]
    assert "invalid book" in gaps[0]["reason"]
    assert c.n_reconnects >= 1


def test_replay_produces_tables_and_flags_invalid(tmp_path):
    raw = tmp_path / "raw.jsonl.gz"
    lines = [json.dumps({"rx_ns": 1, "raw": snapshot_msg([["99", "1.0"]], [["101", "2.0"]])}),
             json.dumps({"rx_ns": 2, "raw": update_msg([["99", "1"]], [], checksum=5)})]
    with gzip.open(raw, "wt") as fh:
        fh.write("\n".join(lines) + "\n")
    stats = replay([raw], tmp_path / "out")
    assert stats["book_states"] == 1 and stats["events"] == 1
