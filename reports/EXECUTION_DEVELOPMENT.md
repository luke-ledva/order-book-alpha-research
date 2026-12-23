# From prediction to modeled execution: development findings

**Status: exploratory, not a holdout test.** An audited touch-only execution scenario was applied to six hours within the original training interval (December 21, 2026, 04:35–10:35 UTC). H6 from the published predictive study remains unanswered. No real orders were sent. No old holdout was rerun.

## Question and result

Can the direction of five-level displayed order-book imbalance survive latency, limited liquidity and hypothetical transaction fees? We used an unoptimized threshold of |OBI5| >= 0.20, a five-second post-fill holding period, requested size 0.01 BTC and 250 ms base latency. 16,928 qualifying signals occurred over 21,600 grid seconds. Signals during outstanding orders or positions are counted but not acted upon.

![Execution economics on the development interval](figures/execution_development.png)

At base latency, the aggressive and hybrid variants produce small positive gross USD results, while both passive variants are negative even before fees. All four are negative after the hypothetical taker/maker fee pair of 10/5 bp per executed leg. None of the 48 nonzero-fee variants (four execution/queue configurations, three latencies, four hypothetical fee schedules) was positive on this slice. This is evidence about the specified counterfactual model, not observed realized profit.

| Execution | Attempts | Fills | Fill rate | Gross USD | Fee-adjusted USD | Net bp / entry notional |
|---|---:|---:|---:|---:|---:|---:|
| Aggressive | 4,175 | 3,043 | 72.9% | +12.32 | -2,063.46 | -19.88 |
| Passive trade-through | 3,160 | 519 | 16.4% | -4.57 | -56.37 | -16.32 |
| Passive at-touch queue | 3,413 | 535 | 15.7% | -4.11 | -61.37 | -16.08 |
| Hybrid | 4,158 | 3,009 | 72.4% | +15.11 | -2,021.80 | -19.85 |
| No trade | 0 | 0 | — | 0 | 0 | — |

Entry notional is the sum over executed entries, not starting capital. Cumulative gross/net USD represents modeled turnover of the small position repeatedly, not a return on account equity. No claim of borrow availability, funded short execution, or deployable capital is made. All fee rates are unverified scenario assumptions, not assertions about current exchange pricing.

For the aggressive case the fee-adjusted mean is about -$0.122 per qualifying signal, with descriptive 95% time-block bootstrap interval approximately [-$0.133, -$0.113]. The denominator includes nonfills and busy signals, but excludes grid seconds without a qualifying signal. Only 12 half-hour blocks support these intervals; this is not confirmatory inference. At 500 ms there is one residual 0.000525 BTC position for each aggressive/hybrid scenario, valued hypothetically at the terminal touch with a fee reserve, not an executed close. No variants had unmarked inventory. At 250 ms all positions closed.

## Audit and limitations

The first pilot engine allowed premature passive fills and discarded entries based on future exit liquidity. V2 separates signal, arrival, fill, exit and expiration. It retains partial inventory and explicitly marks unresolved positions; it rejects invalid/stale quotes and uses actual simulated leg notionals for fees. A separate audit found a repeated-liquidity problem in the first V2 development pass. It was fixed with a conservative shared per-side residual budget; the re-review also required signed displayed-volume changes, exact nullable integer timestamps and terminal stale boundary handling. Earlier exploratory outputs remain local, not silently interpreted as blind tests.

Real queue position and execution priority are unobserved. Trade-through is a hypothetical entry trigger, not proof of fillability; at-touch queue depletion and instantaneous cancellations are scenario assumptions. Receipt-clock matching approximates the information set, not exact venue order arrival. The conservative budget credits observed size changes or sampled touch price changes, but misses intervening replenishment and cannot distinguish genuine changes from updates induced by other orders. A touch is not an entire depth ladder. Short positions are hypothetical; funding, exchange order constraints, impact and capital account constraints are not modeled. No result establishes persistence or actual tradability.

All 60 scenario rows are in [summary.csv](../results/execution_development/summary.csv). Input-slice fingerprints and design/engine/runner hashes are in [protocol.json](../results/execution_development/protocol.json). Private market data and per-signal ledgers are not redistributed. See [the design](../EXECUTION_DESIGN.md) for assumptions and reproduction boundaries.

## Next
Freeze a prospective protocol after verifying source manifests and cross-feed integrity, selecting the primary fee/queue/latency scenario and defining inference independently of outcomes. Use at least seven complete UTC days of newly recorded data after that freeze. The earlier predictive holdout is spent and cannot serve as new economic confirmation.
