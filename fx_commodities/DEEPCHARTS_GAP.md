# DeepCharts feature gap (DeepChart Pro + DeepDom) vs. hypipe

Source: the public pricing pages for DeepChart (Orderflow $45 / Advanced $69 /
Pro $100 per month) and DeepDom ($39 per month), read 2026-12-12. The pages
list one shared feature block for all DeepChart tiers; the stated Pro
differentiator is real gamma/GEX/option-flow data plus more AI tokens.

GUI: `python -m fx_commodities.dashboard` then open `/chart`
(self-contained canvas; no CDN or third-party script).

## Built now (from candle data; * = proxy, not true orderflow)

| DeepCharts feature | hypipe | Where |
|---|---|---|
| Classic Volume | built | volume panel |
| VWAPs and Envelopes | built (session VWAP, +/-1/2 sigma) | `chart_data.vwap_bands` |
| Deep Profile / Volume Profile | built (volume-at-price, POC/VAH/VAL, up/down split) | `chart_data.volume_profile` |
| Cumulative Volume Delta | built* (close-location x volume, per-day cumulative) | `chart_data.cvd_proxy` |
| Important Levels | built (prev-day H/L/C, day open, POC/VAH/VAL) | `chart_data.session_levels` |
| Big Trades | built* (volume z>2 bubbles on bars) | chart.html |
| Deep Stats / Speed of Tape | built* (range, volume vs avg, volume/min, delta) | side panel |
| Deep Zones | built (our pivot/zone engine) | `features/zones.py` |
| Deep Replay | built (bar-by-bar, speed control, future hidden) | chart.html |
| Alerts (price) | built (click to place, sound + toast, fires in replay/live) | chart.html |
| Automated Journal & Metrics | built (win rate, PF, net from journal) | `/api/chart` trades |
| Themes and Sound Kit | built (dark/light, alert beep) | chart.html |
| Cloud Templates & Workspaces | built locally (saved to browser storage) | chart.html |
| Trade markers, SL/TP lines | built (from the journal) | chart.html |
| Kalman trend line | built (ours, not theirs) | `model/kalman.py` |
| Pattern Builder & Auto-Backtester | equivalent: walk-forward + pre-registered grids + gates | `backtest/` |
| Multi-year historical data | built (Dukascopy 1m backfill, tick-capable store) | `data/` |

## Not possible from candle data (needs a feed we do not have)

| Feature | Needs | Status |
|---|---|---|
| Footprint, Deep Print, Imbalance Tracker, true Big Trades, Speed of Tape | tick data with aggressor side | feature math exists (`features/orderflow.py`); needs the live recorder (crypto via Binance, FX via MT5) and a renderer |
| DOM ladder, On-Chart DOM, Liquidity Heatmap, Book Speed, Absorption | L2 depth snapshots | recorder + DOM schema exist; demo ladder in `index.html`; real rendering waits on recorded depth |
| Iceberg / Stoprun detectors, MBO replay, Big Passive Trade | MBO (order-by-order) feed | not available on FX/CFD brokers; out of scope |
| DeepGamma, GEX heatmap/profile, option flow | SPX/NDX options data | out of scope (we do not trade index options here) |
| Range charts, Renko | extra bar types | not built (`volume_bars` exists for ticks) |

## Deliberately not built

Trading terminal / OCO from the chart (execution is separate and gated),
trade copier, AI assistant tokens, Discord, courses, live sessions.
