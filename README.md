# Kairos Engine

**Real-Time Options Trade Timing Intelligence Engine**

> *Kairos* (Καιρός) — the ancient Greek word for "the supreme moment"

## What This Is

Kairos doesn't predict market direction. It answers a harder question:

**"Even if my direction is correct, is THIS exact moment mathematically efficient to enter THIS specific option contract?"**

## Architecture
Market Data → Regime → Structure → Compression → IV State
→ Options Efficiency → Flow/Pressure → Thesis → State Machine → Entry Window

### 8 Engines

| Engine | Purpose |
|--------|---------|
| **Regime** | Classify market state (trend/compression/chaotic/exhaustion/mean-reversion) |
| **Compression** | Detect volatility contraction, velocity, and half-life |
| **Structure** | Find magnetic price zones from PDH/PDL, VWAP, volume nodes, swings |
| **IV State** | Classify implied volatility (compressed/normal/expanding/overexpanded/collapsing) |
| **Options Efficiency** | Delta acceleration, gamma/theta ratio, theta survival, move feasibility |
| **Flow/Pressure** | Level tests, pullback shrinkage, aggression, liquidity depletion |
| **Thesis** | Score primary vs counter thesis, measure separation |
| **State Machine** | 6-gate sequential validation → ENTRY_WINDOW_OPEN |

### State Machine Gates
STRUCTURE → COMPRESSION → PRESSURE → OPTION_EFF → FLOW_CONF → ENTRY
●            ●            ●           ○            ○          ○

ALL gates must be READY. This is NOT `score > 80 = BUY`.

### Additional Analysis

- **OI Center of Gravity** — tracks OI concentration movement (ESTIMATED)
- **Gamma Gravity Map** — estimates gamma exposure across strikes (ESTIMATED)
- **Setup Memory** — stores every setup with forward outcomes for future ML

## Quick Start

```bash
# Install
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Test
pytest tests/ -v

# Run demo
python main.py

# Dashboard
python dashboard.py

# Dashboard with real data
python dashboard.py --csv path/to/nifty_1min.csv

# Backtest with analytics
python -m backtest.run_backtest

# Real-data backtest with simulated option P&L (yfinance, 60 days of 2m bars)
python -m backtest.real_backtest --symbol NIFTY --interval 2m

# API
uvicorn api.main:app --reload --port 8000
```

## Best tested strategy: overnight close-strength (real option prices)

```bash
python -m data.collectors.nse_bhavcopy                 # once: real NIFTY option prices since 2022
python -m backtest.strategy_lab                        # 22 strategies + the winner
python -m backtest.strategy_lab --from 2026-01-01 --lots 1 --capital 15000   # every trade in a period (--to optional)
python -m backtest.strategy_lab --signal HIGH LOW LAST --capital 15000   # daily, ~15:15
```

Rule: if NIFTY ends in the top 20% of its day range buy a call, bottom 20% a put,
otherwise no trade. Second-nearest weekly expiry, premium <= Rs 100. Sell at the
next open, always.

2 lots, all charges, 1 pt slippage per side, Jan 2022 - Dec 2026: 593 trades,
50% winners, Rs +660/trade (t = 2.47), every year positive, 63% of months positive,
worst night Rs -9,229, worst month Rs -14,979. Without the 5 best trades: Rs +239/trade.

### One trade every day, result after 180 days

```bash
python -m backtest.daily_pdf                                       # every trade, two 180-day windows, as a PDF
python -m backtest.strategy_lab --from 2026-01-01 --days 180 --every-day
python -m backtest.strategy_lab --from 2026-01-01 --days 180 --every-day --target 8 --stop 3
python -m backtest.strategy_lab --signal HIGH LOW LAST PREVCLOSE   # always gives a trade
```

Days without a strong close follow the day's direction instead. Rs 15,000, 1 lot,
restarted every January and July since 2022 (10 starts, the last still running):
every day ends up 7 times and loses almost everything 3 times; strong closes only
ends up 9 times and loses almost everything once. The extra weak-day trades average
Rs +8 (t = 0.1): no edge. With 2 lots, 4 of 10 starts are wiped out.

Full trade list: [docs/kairos-180-day-backtest.pdf](docs/kairos-180-day-backtest.pdf).
Rs 15,000 became Rs 71,968 from 1 Jan 2026, but Rs 5,230 from 21 Jun 2026.
Taking profit at +8% of the account with a 3% stop gives Rs 38,147 and Rs 5,251, and ends
up in only 4 of 10 starts. The 3% stop cannot hold when the option gaps overnight.

Know before trading it:

- 2026 (1 lot) is Rs +51,004, but one trade (2 Feb, Rs +51,655) is all of it. The six
  months from 20 Jun to 18 Dec 2026 LOST money.
- It is not daily income: about half of days have no trade and half of trades lose.
- Position size decides survival. Rs 15,000 with 2 lots: 70% chance of being unable
  to afford the next trade within a year; with 1 lot, 19%.
- The contract (next weekly, not nearest) was picked after seeing results, and 22
  strategies were tried, so expect live results to be weaker than the backtest.
- Before Jul 2024 the entry is NSE's official close (a 30-minute average); after that
  it is the real last trade. Deciding at 15:15 instead gives Rs +717/trade (2024+).

## Best formula for a flat Rs 15,000 per trade (no compounding)

```bash
python -m backtest.daily_pdf --flat        # docs/kairos-flat-15000-backtest.pdf, every trade since 2022
```

NIFTY in the top 30% of its day range at the close: buy a call; bottom 30%: a put; middle:
no trade. Second-nearest weekly, premium <= Rs 110, usually 2 lots, sell at the next open.

2022-2026: 847 trades, 50% winners, Rs 411 per trading day (2.7% of Rs 15,000), every year
positive. Rs 216 (1.4%) without the 5 best trades; Rs 232 (1.5%) if fills are 1 point worse.
Only 29% of days make 3% or more, and the worst losing stretch is Rs -48,258, so keep
Rs 30,000-60,000 behind it. Best of 900+ variations; choosing each year's formula from
earlier years only gave about 2% a day.

## Paper trading (real quotes, pretend Rs 15,000)

`paper.py` follows the flat Rs 15,000 formula: it buys from 15:20 and sells at 09:16 the next trading day, using live NSE
bid/ask and all charges. It cannot place a real order. Schedule it with `crontab -e`
(computer on and awake at both times, clock in IST):

```
16-30 9 * * *  cd /path/to/kairos && flock -n data/storage/paper.lock .venv/bin/python paper.py >> data/storage/paper.log 2>&1
20-29 15 * * * cd /path/to/kairos && flock -n data/storage/paper.lock .venv/bin/python paper.py >> data/storage/paper.log 2>&1
```

Each run does only what is still due, so the extra minutes are retries.
`python paper.py --status` shows the total and every trade. Alerts go to the desktop,
and to Telegram if `.env` has `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.

## How the backtest models a trade

`backtest/real_backtest.py` + `backtest/execution.py`:

- Decision on bar *t*'s close, fill at bar *t+1*'s **open** (no same-bar fills)
- Option repriced with Black-Scholes (`engine/options/greeks.py`, trading-time
  units) on every bar's high/low, using real minutes-to-expiry
  (NIFTY weekly = Tuesday, SENSEX = Thursday, BANKNIFTY/FINNIFTY monthly)
- Stop and target both touched in one bar → counted as the **stop**
- Forced exit after 30 min or at 15:20; no overnight holds; one position at a time
- Costs: brokerage, STT, exchange, SEBI, stamp, GST + 0.5 pt slippage per side
- Two baselines the strategy must beat: same times / opposite side, and the
  same trades at **random times** (200 draws → p-value for timing skill)

### Walk-forward (how the defaults were chosen)

```bash
python -m backtest.real_backtest --interval 5m --walk-forward --train-days 15 --test-days 5
```

Market state is computed once per bar; each config in `WF_GRID` is replayed
over it. For every fold the best config on the past `train-days` is scored on
the next `test-days` it has never seen. Only those unseen-day numbers count.

Results on NIFTY, Sep–Dec 2026, India VIX as IV, 1 lot, all costs:

| Run | Trades | Avg R | Note |
|---|---|---|---|
| Old defaults (score 50, big-candle filter, tight stop), unseen days | 51 | −0.145R | before tuning |
| Walk-forward, unseen days | 43 | −0.017R | honest out-of-sample number |
| New defaults, full period (5m) | 40 | +0.059R, PF 1.19, ₹+3,227 | params picked on this data |
| New defaults vs same trades at random times | | p = 0.005 | timing beats random |

Read this as "the costly mistakes are gone and the timing signal is real",
not "this is profitable": ~0R after costs, small samples, one market regime.
Re-run walk-forward on every new month of data before trusting the defaults.

**What is still modelled, not real:** option prices come from Black-Scholes,
not a historical option chain. IV follows India VIX bar by bar (so IV crush is
priced), but VIX is 30-day IV and weekly ATM IV differs, especially near expiry.
No bid-ask beyond the fixed slippage. Treat results as a filter for bad ideas,
not proof of profit.

Lot sizes (NIFTY 65, BANKNIFTY 30, FINNIFTY 60, SENSEX 20) live in
`data/collectors/assets.py`. Account size and risk % live in
`engine/core/config.py`: a signal whose 1-lot risk exceeds the limit is
reported as SIZE REJECTED, never rounded up to 1 lot.

## API Endpoints

- `POST /analyze` — Full pipeline analysis from OHLCV arrays
- `POST /oi-gravity` — OI Center of Gravity
- `POST /gamma-map` — Gamma exposure estimation
- `GET /health` — Status check
- `WS /ws/stream` — WebSocket streaming

## What This Is NOT

- Not a trading journal or P&L tracker
- Not a TradingView clone
- Not "AI predicts stocks"
- Not a broker execution system
- Does NOT claim profitability

## Philosophy

Every threshold is documented with WHY, not just WHAT. Dealer gamma is always labelled ESTIMATED because exact positioning is not publicly observable. ML comes AFTER collecting labelled data, not before.

## Project Status

- [x] Regime Engine V1
- [x] Compression Engine V1
- [x] Structure Engine V1
- [x] IV State Engine V1
- [x] Options Efficiency Engine V1
- [x] Flow/Pressure Engine V1
- [x] Thesis Engine V1
- [x] Entry State Machine V1
- [x] Pipeline Orchestrator
- [x] Setup Memory (SQLite)
- [x] Backtest Engine + Analytics
- [x] OI Center of Gravity
- [x] Gamma Gravity Map
- [x] CSV Data Loader
- [x] REST API + WebSocket
- [x] Terminal Dashboard
- [x] Black-Scholes in trading time + NSE expiry/holiday calendar
- [x] Option P&L backtest with costs, baselines, walk-forward
- [ ] Historical option-chain data (broker API) to replace BS + VIX in backtests
- [ ] Real broker data / execution connector
- [ ] Vanna / Charm flow
- [ ] ML on labelled setup data (needs ~500+ trades first)