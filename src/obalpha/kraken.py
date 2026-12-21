"""Parsing and validation of Kraken WebSocket v2 messages.

Numbers are parsed as ``Decimal`` so that checksums can be verified exactly. Timestamps are normalised to integer
nanoseconds since the Unix epoch (UTC).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


class MessageError(Exception):
    """A message is malformed or fails validation. It must be rejected, not partly processed."""


def loads(text: str | bytes) -> Any:
    return json.loads(text, parse_float=Decimal, parse_int=Decimal)


def to_ns(ts: str) -> int:
    """RFC 3339 timestamp (possibly with nanoseconds, or a trailing Z) to integer nanoseconds, UTC."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return int(t.value)


@dataclass(frozen=True)
class BookMessage:
    kind: str                      # "snapshot" or "update"
    symbol: str
    bids: List[Tuple[Decimal, Decimal]]
    asks: List[Tuple[Decimal, Decimal]]
    checksum: Optional[int]
    exchange_ts_ns: Optional[int]


@dataclass(frozen=True)
class TradeEvent:
    symbol: str
    side: str                      # taker side: "buy" or "sell"
    price: Decimal
    qty: Decimal
    trade_id: Optional[int]
    exchange_ts_ns: Optional[int]
    kind: str                      # "snapshot" or "update"


def _levels(raw: Any, name: str) -> List[Tuple[Decimal, Decimal]]:
    if not isinstance(raw, list):
        raise MessageError(f"{name} is not a list")
    out = []
    for lv in raw:
        if not isinstance(lv, dict) or "price" not in lv or "qty" not in lv:
            raise MessageError(f"malformed {name} level")
        price, qty = lv["price"], lv["qty"]
        if not isinstance(price, Decimal) or not isinstance(qty, Decimal):
            raise MessageError(f"non-numeric {name} level")
        if price <= 0 or qty < 0:
            raise MessageError(f"invalid {name} level price={price} qty={qty}")
        out.append((price, qty))
    return out


def parse_book(msg: Dict[str, Any]) -> Optional[BookMessage]:
    """Return a BookMessage for a book snapshot/update, or None if the message is another channel."""
    if msg.get("channel") != "book":
        return None
    kind = msg.get("type")
    if kind not in ("snapshot", "update"):
        raise MessageError(f"unknown book message type {kind!r}")
    data = msg.get("data")
    if not isinstance(data, list) or len(data) != 1:
        raise MessageError("book message must carry exactly one data element for one symbol")
    d = data[0]
    symbol = d.get("symbol")
    if not isinstance(symbol, str):
        raise MessageError("missing symbol")
    cs = d.get("checksum")
    if cs is not None and not isinstance(cs, Decimal):
        raise MessageError("checksum is not an integer")
    ts = d.get("timestamp")
    return BookMessage(kind=kind, symbol=symbol, bids=_levels(d.get("bids", []), "bids"),
                       asks=_levels(d.get("asks", []), "asks"),
                       checksum=int(cs) if cs is not None else None,
                       exchange_ts_ns=to_ns(ts) if ts else None)


def parse_trades(msg: Dict[str, Any]) -> Optional[List[TradeEvent]]:
    if msg.get("channel") != "trade":
        return None
    kind = msg.get("type")
    if kind not in ("snapshot", "update"):
        raise MessageError(f"unknown trade message type {kind!r}")
    out = []
    for d in msg.get("data", []):
        side = d.get("side")
        if side not in ("buy", "sell"):
            raise MessageError(f"unknown trade side {side!r}")
        price, qty = d.get("price"), d.get("qty")
        if not isinstance(price, Decimal) or not isinstance(qty, Decimal) or price <= 0 or qty <= 0:
            raise MessageError("invalid trade price or quantity")
        tid = d.get("trade_id")
        ts = d.get("timestamp")
        out.append(TradeEvent(symbol=d["symbol"], side=side, price=price, qty=qty,
                              trade_id=int(tid) if tid is not None else None,
                              exchange_ts_ns=to_ns(ts) if ts else None, kind=kind))
    return out
