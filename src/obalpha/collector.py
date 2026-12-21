"""Asynchronous Kraken Spot WebSocket v2 collector.

Behaviour:
* subscribes to ``book`` (with snapshot) and ``trade`` for each symbol;
* writes every raw message, with local receipt time, to a gzip-compressed JSON-lines file (never committed);
* processes messages through ``Processor``; an invalid book closes the connection and triggers resynchronisation;
* reconnects with exponential backoff; a heartbeat watchdog treats silence longer than ``heartbeat_timeout`` as a failure;
* writes a gap log (``gaps.jsonl``) recording every interval during which the book was unavailable and why.

Network access is required to run this module. Unit tests use ``FakeWebSocket`` and never touch the network.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .processing import Processor

log = logging.getLogger("obalpha.collector")
KRAKEN_WS_URL = "wss://ws.kraken.com/v2"


def subscribe_messages(symbols: List[str], depth: int) -> List[str]:
    return [
        json.dumps({"method": "subscribe", "params": {"channel": "book", "symbol": symbols, "depth": depth,
                                                       "snapshot": True}}),
        json.dumps({"method": "subscribe", "params": {"channel": "trade", "symbol": symbols, "snapshot": False}}),
    ]


class GapLog:
    """Records intervals in which order book data is unavailable or invalid."""

    def __init__(self, path: Path):
        self.path = path
        self.open_since: Optional[int] = None
        self.open_reason: Optional[str] = None
        path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, rec: Dict[str, Any]) -> None:
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def open(self, rx_ns: int, reason: str) -> None:
        if self.open_since is None:
            self.open_since, self.open_reason = rx_ns, reason
            log.warning("book unavailable from %d: %s", rx_ns, reason)

    def close(self, rx_ns: int) -> None:
        if self.open_since is not None:
            self._write({"start_rx_ns": self.open_since, "end_rx_ns": rx_ns, "reason": self.open_reason})
            log.info("book resynchronised after %.3f s", (rx_ns - self.open_since) / 1e9)
            self.open_since = self.open_reason = None

    def finish(self, rx_ns: int) -> None:
        self.close(rx_ns) if self.open_since is None else self._write(
            {"start_rx_ns": self.open_since, "end_rx_ns": rx_ns, "reason": self.open_reason + " (session end)"})


@dataclass
class CollectorConfig:
    symbols: List[str]
    depth: int = 10
    out_dir: Path = Path("data/raw/session")
    url: str = KRAKEN_WS_URL
    heartbeat_timeout: float = 5.0
    max_backoff: float = 30.0
    run_seconds: Optional[float] = None
    rotate_seconds: Optional[float] = 3600.0  # start a new raw/records file this often (bounded file size)


class Collector:
    def __init__(self, cfg: CollectorConfig, connect: Optional[Callable[..., Any]] = None):
        self.cfg = cfg
        self.processor = Processor(depth=cfg.depth)
        self.connect = connect
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        self.gaps = GapLog(cfg.out_dir / "gaps.jsonl")
        self.n_messages = 0
        self.n_reconnects = 0
        self.n_segments = 0
        self.raw_path = self.records_path = None
        self._segment_due: Optional[float] = None

    def _new_segment_paths(self) -> None:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        k = 0
        while (self.cfg.out_dir / f"raw_{stamp}_{k:03d}.jsonl.gz").exists():
            k += 1
        tag = f"{stamp}_{k:03d}"
        self.raw_path = self.cfg.out_dir / f"raw_{tag}.jsonl.gz"
        self.records_path = self.cfg.out_dir / f"records_{tag}.jsonl.gz"
        self.n_segments += 1
        self._segment_due = time.time() + self.cfg.rotate_seconds if self.cfg.rotate_seconds else None

    def _write_raw(self, fh, text: str, rx_ns: int) -> None:
        fh.write((json.dumps({"rx_ns": rx_ns, "raw": text}) + "\n").encode())

    def _write_records(self, fh, records: List[Dict[str, Any]]) -> None:
        for r in records:
            fh.write((json.dumps(r, default=str) + "\n").encode())

    async def _session(self, ws, raw_fh, rec_fh, deadline: Optional[float]) -> str:
        """Run one connection. Returns the reason the connection ended."""
        for m in subscribe_messages(self.cfg.symbols, self.cfg.depth):
            await ws.send(m)
        while True:
            if deadline is not None and time.time() >= deadline:
                return "time limit reached"
            if self._segment_due is not None and time.time() >= self._segment_due:
                return "rotate"  # a planned file rotation, not a data gap; the book state is kept
            try:
                text = await asyncio.wait_for(ws.recv(), timeout=self.cfg.heartbeat_timeout)
            except asyncio.TimeoutError:
                self.gaps.open(time.time_ns(), "no message within heartbeat timeout")
                return "heartbeat timeout"
            rx_ns = time.time_ns()
            self.n_messages += 1
            self._write_raw(raw_fh, text if isinstance(text, str) else text.decode(), rx_ns)
            records = self.processor.handle(text, rx_ns)
            self._write_records(rec_fh, records)
            for r in records:
                if r["kind"] == "book" and r.get("resync"):
                    self.gaps.close(rx_ns)
                elif r["kind"] == "invalid":
                    self.gaps.open(rx_ns, f"invalid book: {r['reason']}")
                    return f"invalid book: {r['reason']}"

    async def run(self) -> None:
        import websockets  # imported here so that offline tests never need the network stack
        connect = self.connect or websockets.connect
        deadline = time.time() + self.cfg.run_seconds if self.cfg.run_seconds else None
        backoff = 1.0
        try:
            while deadline is None or time.time() < deadline:
                self._new_segment_paths()
                with gzip.open(self.raw_path, "ab") as raw_fh, gzip.open(self.records_path, "ab") as rec_fh:
                    segment_end = False
                    # Rotation is checked here as well as inside _session, so a silent or reconnecting feed still rotates.
                    while not segment_end and (deadline is None or time.time() < deadline) and (
                            self._segment_due is None or time.time() < self._segment_due):
                        try:
                            async with connect(self.cfg.url, open_timeout=15) as ws:
                                log.info("connected; subscribing to %s (segment %d)", self.cfg.symbols, self.n_segments)
                                backoff = 1.0
                                reason = await self._session(ws, raw_fh, rec_fh, deadline)
                        except Exception as exc:  # network error, DNS failure, server close
                            reason = f"connection error: {exc!r}"
                        if reason == "rotate":
                            segment_end = True
                            break
                        if deadline is not None and time.time() >= deadline:
                            break  # a normal end of the requested session is not a data gap
                        self.gaps.open(time.time_ns(), reason)
                        self.n_reconnects += 1
                        log.warning("reconnecting in %.1f s (%s)", backoff, reason)
                        await asyncio.sleep(backoff)
                        backoff = min(backoff * 2, self.cfg.max_backoff)
                    # the with-block closes this segment's gzip files; a new segment starts if time remains
                if deadline is not None and time.time() >= deadline:
                    break
        finally:
            # Runs on normal end, SIGINT/SIGTERM (as KeyboardInterrupt) and errors alike.
            self.gaps.finish(time.time_ns())
            log.info("finished: %d messages, %d reconnects, %d segments, %d rejected, %d duplicate trades",
                     self.n_messages, self.n_reconnects, self.n_segments, self.processor.rejected,
                     self.processor.duplicates)


class FakeWebSocket:
    """Scripted WebSocket for offline tests. ``script`` is a list of strings or exceptions returned by recv()."""

    def __init__(self, script):
        self.script = list(script)
        self.sent: List[str] = []

    async def send(self, msg: str) -> None:
        self.sent.append(msg)

    async def recv(self):
        if not self.script:
            await asyncio.sleep(3600)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False
