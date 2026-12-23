# Design: Predicting Short-Term Price Movements from Real Order Books

This document was written **before** any empirical analysis was run. Hypotheses, horizons, features, splits, metrics,
and decision rules are fixed here. Any later change must be recorded in the "Amendments" section with a reason and
labelled as exploratory.

## 1. Question
Does information in a live exchange order book (displayed depth, its changes, recent trades) predict the next 1, 5 and
30 seconds of midpoint movement? If so, does that predictability survive realistic execution costs?

## 2. Data
- **Venue:** Kraken public Spot WebSocket v2 (`wss://ws.kraken.com/v2`). Channels: `book` (L2, depth 10 for the primary
  analysis), `trade`, `heartbeat`. The subscription schema and fields follow Kraken's published documentation.
- **Markets:** BTC/USD first. ETH/USD only after BTC/USD is validated end to end.
- **Integrity:** the book is rebuilt locally from a snapshot and incremental updates. Kraken's CRC32 checksum over the top
  10 levels is checked after every update. A checksum mismatch, crossed book, or sequence gap invalidates the book. The
  affected interval is excluded and the book is resynchronised from a fresh snapshot.
- **Timestamps:** the exchange timestamp is used where provided. Local receipt time is recorded for every message. Features
  and labels are computed on the exchange-timestamp clock. Local receipt time is used only to order events from one connection.
- **Licensing:** raw messages and derived per-event data are never committed to this repository. Only aggregate results,
  code and figures are published.

## 3. Sampling and labels
- **Sampling grid:** every 1 second on the exchange clock, using the last valid book state at or before the grid time.
  Grid points inside invalid intervals are dropped.
- **Target:** the sign of the midpoint return over horizon h ∈ {1, 5, 30} seconds: `m(t+h) − m(t)`, where `m = (best bid +
  best ask)/2` from the last valid book at or before the time.
- **Ties:** observations with no midpoint change (ties) are excluded from directional accuracy. Their share is reported.
- **Midpoint vs. executable profit:** the midpoint target is a *statistical* object. Executable profit is evaluated separately
  in section 8 and is never inferred from midpoint accuracy.

## 4. Features (fixed definitions)
- **A. Order book imbalance (OBI):** `(V_bid − V_ask)/(V_bid + V_ask)` over the top k levels, for k ∈ {1, 5, 10}.
- **B. Order flow imbalance (OFI):** Cont, Kukanov & Stoikov (2014) level-1 OFI. Between successive valid book states, the
  bid contribution is +q_b' if the best bid price is unchanged and rose or the price rose, −q_b if it fell, and so on, with
  the ask contribution defined symmetrically. OFI is summed over 1-second windows and normalised by the average depth at
  the top level over the training period.
- **C. Microprice:** `P_micro = (P_ask·Q_bid + P_bid·Q_ask)/(Q_bid + Q_ask)` at the top of book. Feature: `P_micro − m`,
  normalised by the spread.
- **D. Spread and liquidity:** quoted spread, total displayed depth on each side (top 10), and liquidity concentration
  (share of depth at the best level). Used to split the sample into liquidity regimes.
- **E. Trade pressure:** signed traded volume (taker side from the `trade` channel) over the last 5 and 30 seconds, as a
  share of total traded volume in the same window. Only the exchange-reported side is used. No trade-side inference is
  performed.
- **F. Short-term volatility:** realised volatility of 1-second midpoint returns over the previous 60 seconds, using only past
  observations. Used to test regime dependence.

Every feature uses only data at or before its grid time. This is checked by a test that perturbs future events and asserts
that past features are unchanged.

## 5. Hypotheses (primary tests, prespecified)
- **H1 (OBI).** OBI is positively correlated with the future midpoint return at every horizon, and the relationship holds
  at each depth k ∈ {1, 5, 10}. Test: Spearman rank correlation with a block-bootstrap CI (blocks of 5 minutes).
- **H2 (OFI).** OFI has positive correlation with future returns beyond OBI. Test: a logistic model with OBI and OFI,
  compared with a model using OBI only (likelihood-ratio test and held-out log-loss gain).
- **H3 (microprice).** The sign of `P_micro − m` predicts the direction of the next move better than the sign of the recent
  midpoint trend `m_t − m_{t−10 s}` (a conventional midpoint-based predictor). Test: difference in directional accuracy on
  the test period, with a paired block bootstrap.
- **H4 (trade pressure).** Trade pressure adds predictive information beyond OBI and OFI. Test: incremental ROC-AUC and
  log-loss gain on the test period.
- **H5 (decay).** Predictive correlation is larger at 1 s than at 5 s, and larger at 5 s than at 30 s. Test: paired
  bootstrap on the difference of correlations between horizons.
- **H6 (economic value).** No signal produces positive expected net profit after fees, spread crossing, latency, and
  execution constraints, at the fee levels in section 8. Test: net PnL per trade and total net PnL on the test period,
  with confidence intervals, for each strategy and fee scenario.

Multiple-testing family: **all primary tests in H1–H5 at every depth and horizon they are defined for**. H1 has 3 depths ×
3 horizons = 9 tests. H2, H3 and H4 have 3 horizons each = 9 tests. H5 has 2 pairwise horizon comparisons for each of 2
signals = 4 tests. The family is 22 tests. Benjamini–Hochberg is applied within this family at q < 0.10. Exploratory analyses
are reported separately and never enter this family.

## 6. Splits, leakage control and models
- **Chronological split** by exchange time, within each market: training 60%, validation 20%, test 20%. No shuffling.
- **Purging:** a gap of 30 seconds (the longest horizon) is removed between training, validation and test to prevent
  overlapping labels from crossing splits. An embargo of 30 seconds is applied after each split boundary.
- **Normalisation:** means and standard deviations are estimated on the training period only and applied unchanged to
  validation and test.
- **Models:** Model 1 uses OBI (k = 5) alone. Model 2 is an L2-regularised logistic regression on features A–F. Model 3 is a
  ridge-penalised logistic regression with a validation-selected penalty from a fixed grid. Gradient-boosted trees are
  excluded unless time permits, and would be exploratory.
- **Hyperparameter risk:** the penalty grid is fixed in advance (`C ∈ {0.01, 0.1, 1, 10}`) and selected on validation only.
  The test period is opened once for each prespecified comparison.
- **Serial dependence:** standard errors and confidence intervals use block bootstrap with 5-minute blocks, because adjacent
  1-second observations are highly dependent.

## 7. Evaluation metrics
Directional accuracy against the 50% baseline and the majority-class baseline; ROC-AUC; calibration (reliability bins);
Spearman correlation with future return; average forward return by feature quintile; 95% block-bootstrap CIs; stability
across calendar days; performance in high versus low volatility and spread regimes.

## 8. Execution economics
- **Aggressive (taker):** buy at the observed ask and sell at the observed bid after a latency delay. Fill size is capped at
  the displayed quantity at the touch, with further walking of the book at worse prices. Taker fee is charged on notional.
- **Passive (maker):** post at the bid or ask. The fill model is deliberately conservative. A posted order fills only if the
  market trades through its price after posting, with a queue-position haircut. Adverse selection is captured by requiring
  that fills be followed by an adverse midpoint move on average. Maker fee is charged on notional.
- **No-trade baseline:** zero position, zero PnL.
- **Fee grid:** taker ∈ {0.10%, 0.26%, 0.40%, 0.80%}, maker ∈ {0.00%, 0.16%, 0.25%, 0.40%}. Published Kraken rates differ
  by region, account tier and date, and were not verified against a single authoritative source. Results are reported
  across the whole grid, and no single fee level is presented as "the" cost.
- **Latency:** 100 ms and 250 ms scenarios. The order is placed at the first valid book state after the signal time plus latency.
- **Risk limits:** maximum position of 1 BTC equivalent, maximum gross exposure of 1 unit of notional, inventory limit of
  one unit, and a flatten-on-invalid-book rule. Drawdown and capital use are tracked.

## 9. Robustness (prespecified)
- Depth k ∈ {1, 5, 10}.
- Horizons 1, 5 and 30 seconds.
- Fee and latency grid in section 8.
- Calm versus volatile regimes (split at the training-period median of feature F).
- Tight versus wide spread regimes.
- Each collection session analysed separately.

## 10. Limitations accepted in advance
- Level 2 data does not reveal queue position or the full order flow of individual participants.
- Displayed liquidity is not executable liquidity. Hidden orders, iceberg orders and cancellation intent are not observed.
- Passive fill rates are modelled, not observed. The result is a bound, not a backtest of a live strategy.
- A few hours of data cannot establish a persistent signal. The observation period is reported as a sample, not a claim.

## Amendments

Amendments made before any empirical result was computed. All are corrections of implementation or method, not
changes to the hypotheses, the family of 22 tests, or the splits.

1. Traded set in the execution analysis is chosen from features only. An earlier version dropped rows with a zero
   realised move, which used the outcome to select trades. Fixed; guarded by a regression test.
2. Passive exit is at fill time + horizon + latency (was signal time + horizon).
3. Latency sensitivity (100 and 250 ms) and queue-fill sensitivity (0.10, 0.25, 0.50, 1.00) are reported. Base case
   unchanged: 250 ms, 0.25.
4. OFI windows that cross an over-long gap are undefined, not zero.
5. Block-bootstrap p-values are centred on the estimate (the earlier percentile-inversion p-value was invalid).
6. Passive adverse selection (mark-outs by order-book imbalance) is reported as a descriptive analysis; no model is
   fitted to it.
7. Availability clock is receipt time, not exchange time (features, labels, execution). Found during the first
   analysis of real data (2026-12-20). The earlier results were discarded.
8. Block-bootstrap intervals are withheld with fewer than 10 blocks.
9. Robustness checks (partial correlation controlling for the past 1-second move; OBI lagged 60 s as a placebo) are
   added outside the 22-test family and labelled as robustness.


## A10 — post-pilot, before new holdout evaluation (2026-12-23)

The separate review found invalid/reconnect, endpoint-label, nested training-sample, and economic execution defects.
The prior ~15 minute pilot and its commit are retained as exploratory/superseded. None of its observations enter
this new research window. The primary sample starts 2026-12-21 04:35:00 UTC (after the entire pilot hour); the end
is the earlier of both frozen feeds' final reconstructed book receipt times, rounded down to a second, decided
from data quality metadata before inspecting predictive results. The primary is feed 1. The simultaneous feed 2
is a data-integrity cross-check only; never pool them as independent evidence. The same absolute 60/20/20 time
split and 30-second purge/embargo apply; exact bounds are saved before feature evaluation.

- Reconstruct immutable, SHA-256-verified closed raw files using a persistent Processor and bounded typed batches.
  Treat invalid/reject/error records conservatively as invalid until a new snapshot. A resync or stale interval
  breaks continuity; do not use features/labels across those boundaries. Labels cannot extend beyond the actual
  sample. Drop trade snapshots from trade-pressure features. A connection loss not indicated by a record can still
  leave a stale quote up to the 5-second limit; this is disclosed. Live gap logs were not copied.
- Feature construction uses one-hour chunks with 70 seconds preceding and 30 seconds following context, cropped
  to the output interval; synthetic tests compare against the single-pass feature grid. Training and inference
  use receipt-time availability. H2/H4 nested models share training complete cases. Missing primary test rows
  remain in the family of 22 (conservative p=1 contribution to denominator, missing q remains unavailable).
  Existing two-sided centered block-bootstrap intervals and p-values retained; direction must be positive and q<.10.
- H6 is **deferred**, not failed or supported: independent review identified passive timing, retrospective exit
  liquidity selection, stale book/exit sizing, missing confidence intervals and inventory/capital realism. The
  old execution module remains solely for pilot/code regression tests. Do not run it for new economic claims.
- H1–H5 and descriptive calibration/robustness only in the current phase. Some initial design diagnostics
  (likelihood-ratio, H4 incremental AUC, OFI scale convention, calendar/regime robustness) were not implemented
  as written. The implemented nested log-loss gain, raw OFI with training standardization for logistic models,
  and existing six exploratory robustness rows are not silently presented as those missing tests.

Data-quality addendum before predictive evaluation: raw replay located a backward receipt-clock correction of
77.22 ms on feed 1 (2026-12-22 08:59:32.033944 UTC). To avoid reordering causal features/labels across a clock
correction, censor all grid rows within 120 seconds of every verified receipt-clock reversal in the primary
feed. This exceeds the longest feature lookback and target horizon. Locate anomalies using receipt timestamps
only and require raw reversal counts to reconcile to book-receipt anomalies; otherwise stop for inspection.
Require all reconstructed books to be checksum-verified. Chunk labels use the global available sample endpoint
rather than the last row of a sliced chunk, so fractional receipt times do not induce artificial chunk-end gaps.

Pre-outcome data-quality gate: each feed must have at least 90% fresh book coverage on the common receipt-clock
second grid after known anomaly censoring. Top-of-book agreement is descriptive (latency differs across feeds).
No threshold or model settings will be selected based on test returns. Failure stops evaluation for investigation.

### A11 — execution v2 development (2026-12-23)
See [EXECUTION_DESIGN.md](EXECUTION_DESIGN.md). Separate causal lifecycle simulator; old H6 remains unanswered. New work is restricted to a six-hour subset of the original training interval. The A10 predictive holdout is spent and not re-evaluated. Any prospective economic test requires a separate freeze and fresh data.
