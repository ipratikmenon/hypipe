# Plan: high-win-rate 15-minute long/short predictor (order book + supply/demand + big moves)

Status: STOPPED at section 2. G-010 go/no-go ran 2026-12-13: **NO-GO**. Report: `reports/G-010.json`.

## Result of G-010 (dev data only; holdout 2026-08-01..2026-12-11 untouched)

| Cell | Base TP-first rate | Best win rate (trades) | Gross / maker-net at that threshold |
|---|---|---|---|
| BTC A 15m | 0.64 | 0.751 (1,887) | +0.1 / -4.8 bps |
| BTC A 30m | 0.66 | 0.773 (1,142) | +0.8 / -4.0 bps |
| BTC A 60m | 0.68 | 0.758 (743) | +0.9 / -3.9 bps |
| BTC B 30m | 0.24 | 0.520 (475) | +3.5 / -2.2 bps |
| BTC B 60m | 0.26 | 0.490 (526) | +3.9 / -1.9 bps |
| XAU A 15m | 0.56 | 0.798 (277) | +0.9 / -3.8 bps |

(Full curves for all 12 cells are in the report.)

- 85% was not reached in any cell. The model does have skill: it lifts the TP-first rate 8-24
  points above the base rate (design B roughly doubles it: 24% -> 52%).
- Calibrated confidence above ~0.9 did not hold out of sample: thresholds 0.92-0.98 realised
  about 75% wins on BTC A. High-confidence predictions are over-confident across regimes.
- That skill is worth at most +4 bps gross per trade, below even maker-fee costs (4-7 bps).
- Information by group (LightGBM gain share, BTC): flow ~30%, big move ~25-45%, order book ~16-22%,
  supply/demand ~12-23%.
- Ledger: 12 trials added (62 total).

Per section 2 the plan stops here: no G-011, no holdout run, no prediction panel.

## 0. The goal, stated so it can be tested

User goal: at least 85% win rate; long/short calls you can understand; inputs = order book,
supply/demand, big movements; horizon of at least 15 minutes.

Win rate alone is not a profit target. Two systems can both win 85%:

| Design | Win | Loss | Break-even win rate | Fees as a share of the target |
|---|---|---|---|---|
| A. Small target, wide stop (TP 0.25R, SL 1R) | +0.25R | -1R | 80% + costs | large: 4-7 bps on a 15-25 bps BTC target |
| B. Symmetric target, trade only when very sure | +1R | -1R | 50% + costs | small |

A wins often by construction; one loss erases four wins, and fees eat the small target. B needs
real predictive power but abstains most of the time (low coverage). So the target is defined as:

> **On trades actually taken: win rate >= 85% AND expectancy > 0 after fees, with enough trades to
> be measurable (>= 300 on dev), over a 15-60 minute horizon.**

Both designs are tested; the report always shows win rate, expectancy, and coverage (the share of
time we take a position) side by side.

**Feasibility warning (from 50 prior trials).** Gross predictive edge found so far is small
(about +0.1R per trade for BTC zone limit entries). 85% precision on 15-minute direction would be
far beyond anything measured here. Phase 2 is a cheap go/no-go gate that measures the
precision-vs-coverage curve BEFORE any strategy building. If 85% is unreachable at a useful
coverage, the plan stops there and reports it.

## 1. Data (BTC first; gold second, it only has one year)

| Source (data.binance.vision, public, checksummed) | BTCUSDT | XAUUSDT | Size |
|---|---|---|---|
| `bookDepth`: cumulative depth at +/-0.2,1,2,3,4,5% of mid, every 30 s | 2023-01 on | 2025-12-11 on | ~0.7 GB total |
| `metrics`: open interest, long/short ratios, taker buy/sell ratio, 5 min | 2023-01 on | 2025-12-11 on | ~20 MB |
| futures 1m klines (incl. taker-buy volume = aggressor delta) | 2019-12 on | 2025-12-11 on | ~0.1 GB |
| aggTrades (true trade-level aggressor) | already have 2025-12-11..2026-12-11 | same | on disk |
| live recorder (20-level book @100 ms, trades, funding, liquidations) | forward only | forward only | grows ~GB/day |

Ranges: BTC dev 2023-01-01..2026-07-31; BTC/XAU sealed holdout 2026-08-01..2026-12-11. (The
2025-12..2026-07 period was already used as dev data in G-003 and G-008/9, so it cannot be a
holdout. 2026-08..12 has never been read.) XAU dev is only 2025-12-11..2026-07-31: XAU is a
secondary target.

## 2. Go/no-go gate: is 85% reachable at all? (cheap, about a day)

1. Build a 1-minute feature frame (Section 3) and labels for 15/30/60-minute horizons.
2. Train the existing LightGBM + isotonic calibration with purged walk-forward on BTC dev.
3. Plot precision vs coverage: sort predictions by calibrated confidence, and for each
   threshold report win rate, coverage, trade count, and expectancy after maker and taker fees,
   for design A and design B.
4. Gate: continue only if some threshold gives >= 85% win, expectancy > 0 after maker fees, and
   >= 300 trades in dev. This is ONE pre-registered trial (G-010) in the ledger.

## 3. Features (all causal; each named so a prediction can be explained)

Order book (bookDepth; live: 20 levels):
- book imbalance at 0.2% / 1% / 2%: (bid_depth - ask_depth) / (bid + ask)
- depth slope (how fast liquidity thickens away from mid), each side
- liquidity pulled/added: change in near-mid depth over 1, 5, 15 minutes
- imbalance persistence: how long imbalance has kept the same sign

Aggressor flow (klines taker-buy; aggTrades where available):
- delta and delta z-score per minute; CVD slope over 5/15/60 min; CVD-vs-price divergence
- absorption: big delta with little price movement

Supply/demand (existing `features/supply_demand.py`, on 15m and 1h):
- distance to nearest fresh demand and supply (ATR units), `sd_bias`, zone age and width
- "inside a fresh zone now" flags

Big movements:
- impulse flag: 1-5 minute range or body > k x ATR; minutes since the last impulse
- volume z-score; open-interest change; taker long/short ratio change
- realised-volatility regime (existing HAR-RV and HMM)

## 4. Labels and model

- Labels: triple-barrier on 1-minute data. Design A: TP 0.25-0.5R, SL 1R. Design B: symmetric.
  Horizons 15/30/60 min (time barrier). Long and short labelled separately.
- Model: existing LightGBM primary + meta-label ("take it or not") + isotonic calibration +
  split-conformal abstention. Long and short heads are separate.
- Selection: the confidence threshold is chosen on dev to hit 85% win rate with positive
  expectancy, then frozen.

## 5. Making predictions understandable

- Per-prediction reasons from LightGBM feature contributions (`pred_contrib`), grouped as
  "order book", "flow", "supply/demand" and "big move", e.g. "LONG 0.88: bid imbalance at 1%
  +0.12, fresh demand 0.4 ATR below +0.09, buy delta z +0.05".
- `/chart` gets a prediction panel: direction, confidence, the top reasons, and the planned
  entry/stop/target, plus a "no trade" state when confidence is too low.

## 6. Validation and trial budget

- Pre-registered grid G-011 (only if G-010 passes): at most 8 cells (design A/B x horizon
  15/30 x 2 feature subsets). Ledger is at 50 trials; DSR uses the full count.
- Gates as before (PF >= 1.1, max DD <= 10%, PSR >= 0.95, DSR >= 0.5) PLUS win rate >= 85%.
- Holdout 2026-08-01..2026-12-11: the single selected cell, once.
- Then forward paper trading for 2-4 weeks with the live perps recorder (real 100 ms book data,
  no fills sent). Only after that: tiny live size, with the existing executor's risk caps.

## 7. Steps

1. Download bookDepth + metrics + futures klines for BTCUSDT (2023-01..) and XAUUSDT (2025-12-11..). ~0.8 GB.
2. Loaders into the lake + 1-minute feature frame; causality tests.
3. G-010 go/no-go: precision-coverage curve, designs A and B. Report and stop if it fails.
4. If it passes: G-011 grid, selection, one holdout run.
5. Explanations (`pred_contrib`) + `/chart` prediction panel.
6. Forward paper trading on the live recorder.

## 8. What this plan will not do

- Tune until a backtest shows 85%: with enough tries any backtest can, and it fails live.
- Hide a small-target/wide-stop design's tail risk: drawdown and worst losing streak are always reported.
- Use the 2026-08..12 holdout more than once.

## Follow-up: G-011 (design B at 120/240 min) - NO-GO, 2026-12-13

Pre-registered in `evolve/grids/G-011.json`; gate: >=300 dev trades and maker expectancy > 0.

| Cell | Base rate | Best gross (trades) | Maker-net there |
|---|---|---|---|
| BTC 120m | 0.28 | +1.1 bps (8,475) | -4.9 bps |
| BTC 240m | 0.31 | +3.7 bps (1,053, thr 0.50, win 44.5%) | -2.2 bps |
| XAU 120m | 0.24 | +1.0 bps (217) | -5.0 bps |
| XAU 240m | 0.27 | +1.8 bps (254) | -4.0 bps |

Gross edge did not keep growing with horizon: it peaks at ~+4 bps (BTC 240m) and fades at higher
thresholds (over-confidence again). Costs stay 4-7 bps. Ledger: 4 more trials (66). Holdout untouched.
Conclusion: with these features the predictable component is smaller than execution cost at every
horizon from 15 to 240 min.

## Follow-up: G-012 (funding/basis + ETH/SOL/BNB lead-lag) - NO-GO after leak fix, 2026-12-13

New data downloaded (checksummed, ~300 MB): perp-vs-index premium 1m klines and funding rate (BTC, XAU),
ETH/SOL/BNB 1m futures klines (2023-01..2026-11). Liquidation snapshots are NOT published (404), so
that source was dropped. Features: `fd_` (premium, funding, z-scores, changes) and `xa_` (peer
returns, relative return vs the target, peer aggressor delta). Pre-registered as `evolve/grids/G-012.json`
(design B, 60/240m, BTC+XAU).

- First run printed GO: BTC B 60m reached 57% win and +2.4 bps after maker fees.
- That was a LEAK. Binance klines are stamped with the bar OPEN; my as-of join gave each minute the
  premium of the bar that closes one minute later. Fixed (availability = open + 60 s) with a regression test;
  the leaky report is kept as `reports/G-012_prefix_leaky.json` for the record.
- Corrected run: NO-GO. Best BTC 60m gross +2.1 bps (maker -3.8), BTC 240m gross +4.9 at thr 0.70
  (320 trades, maker -1.0), XAU gross <= +2.9. The new groups added no usable edge.
- Ledger: 8 more trials (74 total, the leaky run counts). Holdout untouched.

Lesson: a result that jumps from +4 to +8 bps gross on one new feature group deserves a join audit
before it deserves excitement. The premium look-ahead alone was worth ~+5 bps.

## Follow-up: break-even fee model and prediction panel, 2026-12-13

`backtest/fee_breakeven.py` reruns the walk-forward for chosen cells, keeps every trade, and solves for
the per-leg fee at which mean net P&L is zero (maker scenario: fee on entry and TP exit, taker 5 bps +
0.5 slippage on stop/timeout exits). Report: `reports/fee_breakeven.json`.

| Cell (design B) | Thr | Trades | Gross (95% CI) | Break-even maker fee | Positive half-years |
|---|---|---|---|---|---|
| BTC 240m, base features | 0.50 | 1,053 | +3.7 [+0.1, +7.3] | +0.5 bps | 6/7 |
| BTC 240m, +fd/xa | 0.70 | 320 | +4.9 [-2.8, +12.5] | +1.3 bps | 6/6 |
| BTC 240m, +fd/xa | 0.75 | 295 | +6.0 [-2.0, +13.8] | +2.1 bps | 6/6 |
| BTC 60m, +fd/xa | 0.50 | 3,916 | +2.1 [+1.0, +3.3] | -0.6 bps | 6/7 |
| XAU 240m, +fd/xa | 0.70 | 134 | +2.9 [-5.1, +11.0] | -0.1 bps | 2/2 |

Reading: the best BTC 240m cell breaks even at a ~2 bps maker fee, i.e. the standard USD-M maker rate,
while stops still pay taker. So it is roughly cost-neutral at standard fees and would need a lower
maker rate (VIP tier / rebate) to be positive. But (1) every CI that reaches +6 bps also includes zero;
(2) thr 0.75 was outside the pre-registered G-012 curve (max 0.70), so it is a post-hoc pick; (3) the
only CI that excludes zero (+0.1..+7.3, base features, thr 0.5) breaks even at only 0.5 bps. Not evidence
of an edge; a lead worth ONE pre-registered confirmation (BTC B 240m, +fd/xa, thr 0.70-0.75) on the sealed
holdout only if fee tier is confirmed first. Fees at your account tier must be verified on Binance.

Prediction panel: `model/predictor.py` + `/api/predict` + a card on `/chart`. Trains on dev only (to
2026-07-31), refuses sealed-holdout times (HTTP 403), flags in-sample periods, and explains each
long/short probability with LightGBM `pred_contrib` summed per feature group. Train with
`python -m fx_commodities.model.predictor --train`. It is a decision aid, not a validated signal.

## Sealed-holdout result: G-013 - FAIL, 2026-12-13 (holdout now spent)

Pre-registered in `evolve/grids/G-013.json`: BTC, design B, 240m, +fd/xa features, decision threshold
0.70, holdout 2026-08-01..2026-11-30 (Dec 1-11 klines not downloaded). Pass = >= 150 trades and
maker-net > 0. Report: `reports/G-013.json`. Ledger now 75 trials.

| Threshold | Trades | Win | Gross (95% CI) | Maker-net |
|---|---|---|---|---|
| 0.50 | 108 | 38.0% | -5.6 bps (-18.0..+6.5) | -11.7 bps |
| 0.70 (decision) | 2 | 0% | +15.4 (2 trades) | +7.9 (meaningless) |

- The calibrated confidence that reached 0.70 on dev almost never occurred out of sample (2 trades in
  4 months), so the minimum-trade condition failed. Even at the looser 0.50 the cell lost money
  (gross -5.6 bps), opposite to the dev estimate of +1.0.
- Base rates held (29%/31%), so the market regime was comparable; the model's ranking did not carry over.
- The dev lead (+4.9 bps gross, CI including zero) was most plausibly selection noise after 75 trials.
- Rule from the pre-registration: no retuning after seeing this. The holdout window is spent; any
  further test needs fresh forward data (recorder / paper trading).

## Forward paper trading: G-014 (set up 2026-12-13)

Spec `evolve/grids/G-014.json`; code `fx_commodities/paper_forward.py`; outputs in `reports/forward/`.
- Frozen model: BTC design B 240m with fd/xa features, trained once on 2026-06-01..2026-11-30 (the
  G-013 holdout is spent, so it may be used for training). `--train` refuses to overwrite it.
- Scoring starts 2026-12-12. 2026-12-01..11 (unread old-holdout sliver) is only feature lookback.
- Primary threshold 0.50 (0.70 gave 2 trades in 4 months); 0.6/0.7 tracked. Declared before any forward day.
- Daily run: `python -m fx_commodities.paper_forward evolve/grids/G-014.json` fetches the new daily archives
  (published ~1 day late) and funding via public REST, rescores, and rewrites the trade list. Signals are
  logged append-only with a first-seen time; recomputed probabilities that differ by >0.02 raise a drift flag.
- Rules: STOP at >=60 primary trades with maker-net < -5 bps; CANDIDATE (review only, never auto-live) at >=150
  trades with maker-net > 0 and gross CI lower bound > 0; expires 2027-06-12.
- Expected outcome: failure, per G-013. Rate at 0.50 is ~27 trades/month, so a decision needs ~2-5 months.
- First run (through 2026-12-12): 1,440 minutes scored, no signals yet, no drift.
- Scheduled: Windows task `hypipe-forward-paper`, daily 09:00 local, runs `fx_commodities/run_forward_daily.ps1`
  (logs to `reports/forward/run.log`; `StartWhenAvailable`, so a missed run happens when the PC is next on).
  Verified with a manual trigger (exit 0). Disable with `Disable-ScheduledTask -TaskName hypipe-forward-paper`.
