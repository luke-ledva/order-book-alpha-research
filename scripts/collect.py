#!/usr/bin/env python
"""Record live Kraken Spot L2 book and trades to data/raw/sessions/<name>/ (never committed).

Example:  python scripts/collect.py --symbols BTC/USD --depth 10 --minutes 3 --name verify_btc
"""
import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obalpha.collector import Collector, CollectorConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTC/USD"])
    ap.add_argument("--depth", type=int, default=10, choices=[10, 25, 100])
    ap.add_argument("--minutes", type=float, default=None,
                    help="stop after this many minutes; omit to record until stopped")
    ap.add_argument("--rotate-minutes", type=float, default=60.0, help="start a new raw file this often")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # SIGTERM (e.g. from launchd or kill) is turned into KeyboardInterrupt so the gzip files and gap log close cleanly.
    def _interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _interrupt)
    cfg = CollectorConfig(symbols=args.symbols, depth=args.depth,
                          out_dir=ROOT / "data" / "raw" / "sessions" / args.name,
                          run_seconds=args.minutes * 60 if args.minutes else None,
                          rotate_seconds=args.rotate_minutes * 60)
    try:
        asyncio.run(Collector(cfg).run())
    except KeyboardInterrupt:
        logging.getLogger("obalpha.collector").info("stopped by signal; files closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
