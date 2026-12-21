"""Turns raw Kraken WebSocket messages into validated book states and trades.

The same ``Processor`` is used by the live collector and by offline replay, so both paths produce identical records
from identical raw messages. Every record carries an explicit ``kind``. Invalid books are reported as ``invalid``
records and produce no book-state rows until a snapshot resynchronises them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, List, Optional, Set

from .book import BookError, LocalBook
from .kraken import MessageError, loads, parse_book, parse_trades


def _f(x: Optional[Decimal]) -> Optional[float]:
    return None if x is None else float(x)


@dataclass
class Processor:
    depth: int = 10
    books: Dict[str, LocalBook] = field(default_factory=dict)
    seen_trade_ids: Dict[str, Set[int]] = field(default_factory=dict)
    rejected: int = 0
    duplicates: int = 0

    def _book(self, symbol: str) -> LocalBook:
        if symbol not in self.books:
            self.books[symbol] = LocalBook(depth=self.depth)
        return self.books[symbol]

    def handle(self, text: str | bytes, rx_ns: int) -> List[Dict[str, Any]]:
        """Process one raw message. Returns zero or more records. Never raises for bad input."""
        try:
            obj = loads(text)
        except Exception as exc:  # malformed JSON is rejected, not partly processed
            self.rejected += 1
            return [{"kind": "reject", "rx_ns": rx_ns, "reason": f"json: {exc}"}]
        if not isinstance(obj, dict):
            self.rejected += 1
            return [{"kind": "reject", "rx_ns": rx_ns, "reason": "message is not an object"}]
        channel = obj.get("channel")
        if channel in ("heartbeat", "status") or obj.get("method") in ("subscribe", "unsubscribe", "pong"):
            if obj.get("success") is False:
                return [{"kind": "error", "rx_ns": rx_ns, "reason": str(obj.get("error"))}]
            return [{"kind": channel or obj.get("method"), "rx_ns": rx_ns}]
        try:
            bm = parse_book(obj)
            if bm is not None:
                return self._book_records(bm, rx_ns)
            trades = parse_trades(obj)
            if trades is not None:
                return self._trade_records(trades, rx_ns)
        except (MessageError, KeyError, TypeError, ValueError) as exc:
            self.rejected += 1
            return [{"kind": "reject", "rx_ns": rx_ns, "reason": f"validation: {exc}"}]
        return [{"kind": "other", "rx_ns": rx_ns}]

    def _book_records(self, bm, rx_ns: int) -> List[Dict[str, Any]]:
        book = self._book(bm.symbol)
        try:
            if bm.kind == "snapshot":
                book.apply_snapshot(bm.bids, bm.asks, bm.checksum)
            else:
                book.apply_update(bm.bids, bm.asks, bm.checksum)
        except BookError as exc:
            book.valid = False
            book.last_error = str(exc)
        if not book.valid:
            return [{"kind": "invalid", "symbol": bm.symbol, "rx_ns": rx_ns, "ts_ns": bm.exchange_ts_ns,
                     "reason": book.last_error or "invalid"}]
        bids, asks = book.top_levels(self.depth)
        bv1, av1 = book.depth_volume(1)
        bv5, av5 = book.depth_volume(5)
        bv10, av10 = book.depth_volume(10)
        b, a = book.best_bid(), book.best_ask()
        return [{
            "kind": "book", "symbol": bm.symbol, "rx_ns": rx_ns, "ts_ns": bm.exchange_ts_ns,
            "resync": bm.kind == "snapshot", "bid1": _f(b), "ask1": _f(a),
            "bid1_qty": _f(book.bids.get(b)) if b is not None else None,
            "ask1_qty": _f(book.asks.get(a)) if a is not None else None,
            "mid": _f(book.midpoint()), "spread": _f(book.spread()),
            "bv1": _f(bv1), "av1": _f(av1), "bv5": _f(bv5), "av5": _f(av5), "bv10": _f(bv10), "av10": _f(av10),
            "n_bid_levels": len(bids), "n_ask_levels": len(asks),
            "checksum_checked": bm.checksum is not None,
        }]

    def _trade_records(self, trades, rx_ns: int) -> List[Dict[str, Any]]:
        out = []
        for t in trades:
            seen = self.seen_trade_ids.setdefault(t.symbol, set())
            if t.trade_id is not None:
                if t.trade_id in seen:
                    self.duplicates += 1
                    continue
                seen.add(t.trade_id)
            out.append({"kind": "trade", "symbol": t.symbol, "rx_ns": rx_ns, "ts_ns": t.exchange_ts_ns,
                        "side": t.side, "price": float(t.price), "qty": float(t.qty),
                        "trade_id": t.trade_id, "snapshot": t.kind == "snapshot"})
        return out
