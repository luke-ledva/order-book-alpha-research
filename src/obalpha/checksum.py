"""Kraken WebSocket v2 book checksum (CRC32 over the top 10 levels).

Specification: https://docs.kraken.com/exchange/guides/websockets/book-checksum-v2
Prices and quantities must keep the digits the server sent, including trailing zeros. They are therefore parsed as
``decimal.Decimal`` and formatted with ``format(value, "f")``, never as binary floats.
"""
from __future__ import annotations

import zlib
from decimal import Decimal
from typing import Iterable, Tuple

TOP_N = 10


def digits(value: Decimal) -> str:
    """Digits of a decimal with the decimal point removed and leading zeros stripped, keeping trailing zeros."""
    return format(value, "f").replace(".", "").lstrip("0")


def checksum_string(asks: Iterable[Tuple[Decimal, Decimal]], bids: Iterable[Tuple[Decimal, Decimal]]) -> str:
    """Concatenate top-10 asks (low to high) then top-10 bids (high to low), as the spec defines."""
    asks_sorted = sorted(asks, key=lambda lv: lv[0])[:TOP_N]
    bids_sorted = sorted(bids, key=lambda lv: lv[0], reverse=True)[:TOP_N]
    parts = []
    for price, qty in list(asks_sorted) + list(bids_sorted):
        parts.append(digits(price) + digits(qty))
    return "".join(parts)


def crc32_unsigned(text: str) -> int:
    return zlib.crc32(text.encode("ascii")) & 0xFFFFFFFF
