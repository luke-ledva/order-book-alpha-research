"""Reconstruction tests. The checksum known-answer is Kraken's published example (spec page, 2026 revision)."""
from decimal import Decimal as D

import pytest

from obalpha.book import BookError, LocalBook
from obalpha.checksum import checksum_string, crc32_unsigned, digits

KRAKEN_ASKS = [(D("45285.2"), D("0.00100000")), (D("45286.4"), D("1.54571953")), (D("45286.6"), D("1.54571109")),
               (D("45289.6"), D("1.54560911")), (D("45290.2"), D("0.15890660")), (D("45291.8"), D("1.54553491")),
               (D("45294.7"), D("0.04454749")), (D("45296.1"), D("0.35380000")), (D("45297.5"), D("0.09945542")),
               (D("45299.5"), D("0.18772827"))]
KRAKEN_BIDS = [(D("45283.5"), D("0.10000000")), (D("45283.4"), D("1.54582015")), (D("45282.1"), D("0.10000000")),
               (D("45281.0"), D("0.10000000")), (D("45280.3"), D("1.54592586")), (D("45279.0"), D("0.07990000")),
               (D("45277.6"), D("0.03310103")), (D("45277.5"), D("0.30000000")), (D("45277.3"), D("1.54602737")),
               (D("45276.6"), D("0.15445238"))]


def test_digits_keeps_trailing_zeros_and_drops_leading_zeros():
    assert digits(D("0.10000000")) == "10000000"
    assert digits(D("0.00100000")) == "100000"
    assert digits(D("45285.2")) == "452852"
    assert digits(D("1")) == "1"


def test_kraken_published_checksum_example_matches():
    s = checksum_string(KRAKEN_ASKS, KRAKEN_BIDS)
    assert s.startswith("45285210000045286415457195345286615457110945289615456091145290215890660")
    assert crc32_unsigned(s) == 3310070434


def test_snapshot_is_valid_when_checksum_matches():
    b = LocalBook(depth=10)
    b.apply_snapshot(KRAKEN_BIDS, KRAKEN_ASKS, checksum=3310070434)
    assert b.valid and b.last_error is None
    assert b.best_bid() == D("45283.5") and b.best_ask() == D("45285.2")


def test_checksum_mismatch_invalidates_book():
    b = LocalBook(depth=10)
    b.apply_snapshot(KRAKEN_BIDS, KRAKEN_ASKS, checksum=3310070435)
    assert not b.valid
    assert "checksum mismatch" in b.last_error


def test_quantity_update_and_zero_removal_and_ordering():
    b = LocalBook(depth=10)
    b.apply_snapshot(KRAKEN_BIDS, KRAKEN_ASKS)
    # Remove best ask (qty 0), set a new level in between, and change a bid quantity.
    b.apply_update([(D("45283.5"), D("0.5"))], [(D("45285.2"), D("0")), (D("45285.0"), D("2.0"))])
    assert b.best_ask() == D("45285.0")
    assert b.bids[D("45283.5")] == D("0.5")
    bids, asks = b.top_levels(3)
    assert [p for p, _ in asks] == sorted(p for p, _ in asks)
    assert [p for p, _ in bids] == sorted((p for p, _ in bids), reverse=True)


def test_multiple_updates_to_same_level_in_one_message_apply_in_order():
    b = LocalBook(depth=10)
    b.apply_snapshot([(D("100"), D("1"))], [(D("101"), D("1"))])
    b.apply_update([(D("100"), D("2")), (D("100"), D("0")), (D("100"), D("3"))], [])
    assert b.bids[D("100")] == D("3")


def test_depth_truncation_drops_levels_beyond_subscribed_depth():
    b = LocalBook(depth=2)
    b.apply_snapshot([(D("100"), D("1")), (D("99"), D("1"))], [(D("101"), D("1")), (D("102"), D("1"))])
    b.apply_update([(D("98"), D("1"))], [(D("103"), D("1"))])
    assert sorted(b.bids, reverse=True) == [D("100"), D("99")]
    assert sorted(b.asks) == [D("101"), D("102")]


def test_crossed_book_is_rejected():
    b = LocalBook(depth=10)
    b.apply_snapshot([(D("101"), D("1"))], [(D("100"), D("1"))])
    assert not b.valid and "crossed" in b.last_error


def test_update_to_invalid_book_is_refused_until_resync():
    b = LocalBook(depth=10)
    b.apply_snapshot([(D("101"), D("1"))], [(D("100"), D("1"))])
    with pytest.raises(BookError):
        b.apply_update([], [])
    b.apply_snapshot([(D("99"), D("1"))], [(D("100"), D("1"))])
    assert b.valid


def test_negative_quantity_rejected():
    b = LocalBook(depth=10)
    b.apply_snapshot([(D("99"), D("1"))], [(D("100"), D("1"))])
    with pytest.raises(BookError):
        b.apply_update([(D("99"), D("-1"))], [])


def test_midpoint_and_spread():
    b = LocalBook(depth=10)
    b.apply_snapshot([(D("99"), D("1"))], [(D("101"), D("1"))])
    assert b.midpoint() == D("100") and b.spread() == D("2")
