"""Local L2 order book rebuilt from Kraken snapshots and incremental updates.

Invariants enforced after every message:
* every price level has a strictly positive quantity;
* the book is not crossed (best bid < best ask);
* the book holds at most ``depth`` levels per side (levels beyond the subscribed depth are dropped, because Kraken does
  not send zero-quantity removals for them);
* when a checksum is supplied it matches the CRC32 of the top 10 levels.

Any violation marks the book invalid. An invalid book is never used for features or labels until a fresh snapshot
resynchronises it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from .checksum import checksum_string, crc32_unsigned


class BookError(Exception):
    """Raised when a message cannot be applied without corrupting the book."""


@dataclass
class LocalBook:
    depth: int = 10
    bids: Dict[Decimal, Decimal] = field(default_factory=dict)
    asks: Dict[Decimal, Decimal] = field(default_factory=dict)
    valid: bool = False
    last_error: Optional[str] = None
    n_updates: int = 0

    # ---- state transitions -------------------------------------------------
    def reset(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self.valid = False

    def apply_snapshot(self, bids: List[Tuple[Decimal, Decimal]], asks: List[Tuple[Decimal, Decimal]],
                       checksum: Optional[int] = None) -> None:
        self.reset()
        self._set_levels(self.bids, bids)
        self._set_levels(self.asks, asks)
        self._truncate()
        self.n_updates = 0
        self._finish(checksum)

    def apply_update(self, bids: List[Tuple[Decimal, Decimal]], asks: List[Tuple[Decimal, Decimal]],
                     checksum: Optional[int] = None) -> None:
        if not self.valid:
            raise BookError("update applied to an invalid book; resynchronise from a snapshot first")
        # Several updates to one price level may appear in one message; they are applied in order.
        self._set_levels(self.bids, bids)
        self._set_levels(self.asks, asks)
        self._truncate()
        self.n_updates += 1
        self._finish(checksum)

    # ---- helpers ------------------------------------------------------------
    @staticmethod
    def _set_levels(side: Dict[Decimal, Decimal], levels: List[Tuple[Decimal, Decimal]]) -> None:
        for price, qty in levels:
            if qty == 0:
                side.pop(price, None)
            elif qty < 0:
                raise BookError(f"negative quantity {qty} at price {price}")
            else:
                side[price] = qty

    def _truncate(self) -> None:
        if len(self.bids) > self.depth:
            keep = sorted(self.bids, reverse=True)[: self.depth]
            self.bids = {p: self.bids[p] for p in keep}
        if len(self.asks) > self.depth:
            keep = sorted(self.asks)[: self.depth]
            self.asks = {p: self.asks[p] for p in keep}

    def _finish(self, checksum: Optional[int]) -> None:
        self.valid = True
        self.last_error = None
        if self.is_crossed():
            self._invalidate("crossed book (best bid >= best ask)")
            return
        if checksum is not None:
            computed = crc32_unsigned(checksum_string(self.asks.items(), self.bids.items()))
            if computed != int(checksum):
                self._invalidate(f"checksum mismatch: expected {checksum}, computed {computed}")

    def _invalidate(self, reason: str) -> None:
        self.valid = False
        self.last_error = reason

    # ---- queries ------------------------------------------------------------
    def best_bid(self) -> Optional[Decimal]:
        return max(self.bids) if self.bids else None

    def best_ask(self) -> Optional[Decimal]:
        return min(self.asks) if self.asks else None

    def is_crossed(self) -> bool:
        b, a = self.best_bid(), self.best_ask()
        return b is not None and a is not None and b >= a

    def top_levels(self, k: int) -> Tuple[List[Tuple[Decimal, Decimal]], List[Tuple[Decimal, Decimal]]]:
        bids = sorted(self.bids.items(), key=lambda lv: lv[0], reverse=True)[:k]
        asks = sorted(self.asks.items(), key=lambda lv: lv[0])[:k]
        return bids, asks

    def depth_volume(self, k: int) -> Tuple[Decimal, Decimal]:
        bids, asks = self.top_levels(k)
        return sum((q for _, q in bids), Decimal(0)), sum((q for _, q in asks), Decimal(0))

    def midpoint(self) -> Optional[Decimal]:
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else (a + b) / 2

    def spread(self) -> Optional[Decimal]:
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else a - b
