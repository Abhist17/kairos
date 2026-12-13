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
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy pydantic ruff pytest fastapi uvicorn websockets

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

**What is still modelled, not real:** option prices come from BS with IV held
at entry (no historical option chain, no IV crush), and IV itself is a
realised-vol proxy unless live NSE chain IV is available. Treat results as a
filter for bad ideas, not proof of profit.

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
- [ ] Real broker data connector
- [ ] Vanna / Charm flow
- [ ] ML on labelled setup data