# Order-Book Alpha Research

**Can a live limit order book predict the next few seconds of price movement?** A receipt-time-aware study of Kraken BTC/USD, from raw market-data collection and checksum verification to chronological held-out prediction. This is **predictive research with a separate exploratory execution model, not verified live trading**.

The post-pilot sample spans approximately 58 hours on December 21–23, 2026. In its 11.6-hour holdout, displayed imbalance predicted future midpoint moves at all three horizons, peaking at five seconds; incremental order-flow information was small. The original economic hypothesis remains unanswered. A separate, audited development-only execution model tests hypothetical frictions without revisiting the old holdout.

![Held-out order-book predictive results](reports/figures/frozen_predictability.png)

| Headline | Frozen evidence |
|---|---|
| Replay integrity | 31.97M book states across two concurrent feeds; all checksum-verified |
| Primary valid observations | 206,261 one-second grid rows; 41,704 held out |
| Five-level imbalance | 5s Spearman 0.395, 95% CI [0.375, 0.414] |
| Tuned logistic model | 77.6%, 69.8%, 57.1% accuracy at 1s/5s/30s, **conditional on non-tied complete cases** |
| Prespecified predictive comparisons | 16/22 positive and BH q < 0.10; full monotonic decay rejected by the 1s→5s pattern |
| Trading profitability | **Not established; H6 deferred** |

[Full results](reports/RESULTS.md) · [Design and amendments](DESIGN.md) · [Audit](AUDIT.md) · [Recording runbook](RECORDING.md) · [Aggregate results](results/frozen_20261223/)

## Architecture

```mermaid
flowchart LR
    A[Two concurrent BTC/USD feeds] --> B[Immutable closed segments + SHA-256]
    B --> C[Bounded raw replay + CRC32 integrity]
    C --> D[Receipt-time grid + discontinuity masks]
    D --> E[Chronological train / validation / holdout]
    E --> F[Predictive models + time-block bootstrap]
    C --> G[Cross-feed quality gate]
    G --> E
    F --> H[Aggregate metrics + calibration + audit]
```

The feeds are simultaneous observations of the same market, not independent replications. Feed 1 is the primary research dataset; feed 2 is only an integrity check. Features use the local receipt clock to prevent exchange-timestamp latency from leaking information. Clock reversals, known invalidity, stale books and resynchronization boundaries are handled explicitly.

## Reproduce

Offline synthetic tests and the committed output checker require no external data or paid service:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/check_frozen_outputs.py
python scripts/plot_frozen_results.py
```

Full historical replay requires the privately collected, immutable input snapshot (manifest SHA-256 in `protocol.json`). Raw or per-event data are not redistributed. Given that snapshot:

```bash
python scripts/replay_frozen.py --snapshot /path/to/frozen_snapshot --feed btc_feed_1 --out data/derived/frozen_feed_1
python scripts/replay_frozen.py --snapshot /path/to/frozen_snapshot --feed btc_feed_2 --out data/derived/frozen_feed_2
python scripts/quality_frozen.py --primary data/derived/frozen_feed_1 --secondary data/derived/frozen_feed_2 --out data/frozen_quality.json
# Code/config and output path must be frozen; use a separate directory for any new analysis.
python scripts/run_frozen_research.py --primary data/derived/frozen_feed_1 --secondary data/derived/frozen_feed_2 --manifest /path/to/frozen_snapshot/manifest.json --out results/reproduction
```

The original collector code, validation fixtures and superseded execution module are retained for provenance; **do not interpret the legacy execution module as reliable trading evidence**. The pilot report is [superseded](results/PRELIMINARY_FINDINGS.md). All 22 predictive test results, including negative outcomes, are published.

## Execution research (development only)

![Execution economics](reports/figures/execution_development.png)

A separate causal lifecycle simulator handles latency, touch liquidity, partial fills, queue scenarios, explicit inventory and per-leg fees. In a six-hour **training-only** slice, aggressive and hybrid variants show tiny positive gross results; none of the 48 nonzero-fee sensitivity variants is positive. These are hypothetical modeled economics, not observed profits or a new holdout. [Development report](reports/EXECUTION_DEVELOPMENT.md) · [Execution design](EXECUTION_DESIGN.md) · [Aggregate results](results/execution_development/summary.csv).

With the private original replay and manifest available, run `python scripts/run_execution_development.py`. The script is restricted to the designated training interval. Plot the committed aggregates without private data using `python scripts/plot_execution_development.py`.

## Limitations and licensing

One asset, one venue, roughly 2.4 days and a single chronological holdout. Direction metrics exclude ties; model-specific complete-case sets differ, so simple accuracy comparisons across models do not isolate incremental gains. Neither spread capture nor passive fills can be inferred from midpoint returns. The audited V2 simulator is development-only; H6 requires a newly frozen prospective evaluation on fresh data. See the audit for implementation deviations, including unimplemented design diagnostics. No claim of live execution, calibrated fill probability, or tradable profit is made.

The MIT license covers original code and documentation only. No license to redistribute exchange messages or derived per-event records is claimed. Only aggregate outputs are committed. Obtain independent authorization for any market data you use.

### Next registered study: prospective execution

[A12 protocol](PROSPECTIVE_DESIGN.md) and [pre-window code fingerprints](prospective_freeze.json) register an untouched seven-day UTC interval (December 24–30, 2026). The existing two supervised recorders collect the stream; no strategy outcomes are opened until the window has closed, a sealed snapshot exists and both feed quality gates pass. The freeze is a commitment to the specified simulated execution assumptions, not a claim of live trading.

Local commands (run from the repository; private market records are ignored):
```bash
python scripts/prospective_capture.py
# Only after 2026-12-31 00:00 UTC and the next raw segment exists:
python scripts/prospective_capture.py --seal data/prospective_snapshot_a12
python scripts/run_execution_prospective.py --snapshot data/prospective_snapshot_a12 --out data/prospective_a12
```
