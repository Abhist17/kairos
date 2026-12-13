"""
Kairos Engine — Real Data Backtest

Downloads actual NIFTY history via yfinance, runs every candle
through the full pipeline + signal generator, tracks what
would have happened if you followed every signal.

No cherry-picking. Every signal recorded with forward outcomes.

Usage:
    python -m backtest.real_backtest
    python -m backtest.real_backtest --symbol BANKNIFTY --days 30
    python -m backtest.real_backtest --interval 5m --days 60
"""

import argparse
import os
import sqlite3
import numpy as np
from pathlib import Path

import itertools
from dataclasses import replace
from datetime import time as dtime

from engine.core.config import EngineConfig

from engine.pipeline.signal_generator import SignalGenerator
from engine.options.greeks import minutes_to_expiry
from data.collectors.assets import get_asset, interval_minutes
from backtest.execution import simulate


B = "\033[1m"
R = "\033[0m"
GRN = "\033[92m"
RED = "\033[91m"
YEL = "\033[93m"
CYN = "\033[96m"
MAG = "\033[95m"
GRY = "\033[90m"

SYMBOL_MAP = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
    "RELIANCE": "RELIANCE.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "TCS": "TCS.NS",
    "SBIN": "SBIN.NS",
}

PERIOD_MAP = {
    "1m": "7d",
    "2m": "60d",
    "5m": "60d",
    "15m": "60d",
}


class RealBacktest:
    def __init__(self, db_path: str = "data/storage/real_backtest.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        if os.path.exists(db_path):
            os.remove(db_path)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()
        self.db_path = db_path

    def _create_tables(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                candle_idx INTEGER,
                spot REAL,
                strike REAL,
                option_type TEXT,
                bias TEXT,
                premium REAL,
                stoploss REAL,
                target REAL,
                confidence REAL,
                feasibility REAL,
                gamma_theta REAL,
                survival_minutes REAL,
                regime TEXT,
                thesis_separation REAL,
                fwd_1 REAL, fwd_2 REAL, fwd_3 REAL,
                fwd_5 REAL, fwd_10 REAL, fwd_15 REAL, fwd_30 REAL,
                max_favorable REAL,
                max_adverse REAL,
                entry_premium REAL,
                exit_premium REAL,
                exit_reason TEXT,
                pnl_rs REAL,
                costs_rs REAL,
                r_multiple REAL,
                direction_correct INTEGER,
                hit_target INTEGER,
                hit_stoploss INTEGER,
                result TEXT
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS all_states (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candle_idx INTEGER,
                timestamp TEXT,
                price REAL,
                regime TEXT,
                bias TEXT,
                trade_state TEXT,
                entry_window TEXT,
                regime_confidence REAL,
                compression_score REAL,
                structure_score REAL,
                pressure_score REAL,
                thesis_separation REAL,
                iv_state TEXT,
                gates_ready INTEGER
            )
        """)
        self.conn.commit()

    def run(
        self,
        symbol: str = "NIFTY",
        interval: str = "2m",
        days: int = 30,
        config: EngineConfig | None = None,
    ) -> dict:
        if not self.prepare(symbol, interval, days):
            return {}
        signals, trades = self.replay(config, record=True)
        self.conn.commit()
        pnl = self._pnl_report(trades, self.min_c)
        report = self._print_report(
            signals, len(self.states), symbol, interval, self.timestamps
        )
        return {**report, **pnl}

    def prepare(self, symbol: str, interval: str, days: int) -> bool:
        """Download data and compute the market state of every bar ONCE.
        Decisions are replayed on these states (cheap), so many configs can be tested."""
        print(f"\n{B}{CYN}{'=' * 80}{R}")
        print(f"{B}{CYN}  KAIROS — Real Data Backtest{R}")
        print(f"{B}{CYN}{'=' * 80}{R}")

        closes, highs, lows, opens, volumes, timestamps, iv = self._download(
            symbol, interval, days
        )
        if closes is None or len(closes) < 130:
            n = len(closes) if closes is not None else 0
            print(f"{RED}Not enough data. Got {n} candles.{R}")
            return False

        print(f"  Candles: {len(closes)}")
        print(f"  Range:   {timestamps[0]} → {timestamps[-1]}")
        print(f"  Price:   {closes[0]:,.2f} → {closes[-1]:,.2f}")
        print(f"  IV:      {'India VIX (real implied vol)' if iv is not None else 'realised-vol proxy'}")

        self.symbol = symbol
        self.bar_minutes = interval_minutes(interval)
        self.asset = asset = get_asset(symbol)
        self.ohlc = (opens, highs, lows, closes)
        self.timestamps = timestamps
        self.iv_path = iv
        total = len(closes)

        # Last bar a trade entered at k may be held to: same day, <= 15:20
        day_last = {}
        for k, t in enumerate(timestamps):
            if t.time() <= dtime(15, 20):
                day_last[t.date()] = k
        self.last_idx = [day_last.get(t.date(), -1) for t in timestamps]

        pipeline = SignalGenerator(asset.strike_step, self.bar_minutes).pipeline
        self.min_c = pipeline.min_candles
        self.states, self.dte = {}, {}
        self.iv_at = np.full(total, 0.15)

        print(f"\n  Computing market state for {total - self.min_c} candles...\n")
        progress_step = max(1, (total - self.min_c) // 40)
        for i in range(self.min_c, total):
            ts = timestamps[i - 1]
            dte = minutes_to_expiry(ts, asset.expiry_weekday, asset.monthly_expiry)
            state = pipeline.process(
                closes[:i], highs[:i], lows[:i], opens[:i], volumes[:i],
                iv[:i] if iv is not None else None,
                symbol, ts, dte,
            )
            self.states[i], self.dte[i] = state, dte
            self.iv_at[i] = state.iv.current_iv or 0.15
            self.conn.execute(
                """INSERT INTO all_states
                   (candle_idx, timestamp, price, regime, bias, trade_state,
                    entry_window, regime_confidence, compression_score,
                    structure_score, pressure_score, thesis_separation,
                    iv_state, gates_ready)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    i, str(ts), float(closes[i - 1]),
                    state.regime.value, state.bias.value,
                    state.trade_state.value, state.entry_window.value,
                    state.regime_metrics.regime_confidence,
                    state.compression.compression_score,
                    state.structure.structure_score,
                    state.flow.pressure_score, state.thesis.separation,
                    state.iv.state.value,
                    sum(1 for g in state.state_machine.gates if g.ready),
                ),
            )
            if (i - self.min_c) % progress_step == 0:
                pct = (i - self.min_c) / (total - self.min_c) * 100
                done = int(pct / 2.5)
                print(
                    f"\r  [{GRN}{'█' * done}{GRY}{'░' * (40 - done)}{R}] {pct:.0f}%  "
                    f"candle {i}/{total}",
                    end="",
                    flush=True,
                )
        self.conn.commit()
        print(f"\r  [{'█' * 40}] 100%  Done.{' ' * 30}")
        return True

    def replay(self, config: EngineConfig | None = None, record: bool = False):
        """Run signal decisions + simulated fills over the prepared states."""
        o, h, lo, c = self.ohlc
        sg = SignalGenerator(self.asset.strike_step, self.bar_minutes, config=config)
        self.max_hold = sg.config.risk.max_hold_minutes
        step = self.asset.strike_step
        signals, trades = [], []
        busy_until = -1
        pending_pnl: list[tuple[int, float]] = []

        for i in range(self.min_c, len(self.timestamps)):
            # Realised P&L only reaches the loss limit once the trade has exited
            for item in [p for p in pending_pnl if p[0] < i]:
                sg.record_pnl(item[1])
                pending_pnl.remove(item)

            state = self.states[i]
            signal = sg.decide(
                state, c[:i], h[:i], lo[:i], self.timestamps[i - 1], self.dte[i], self.symbol
            )
            if not signal:
                continue

            tr = None
            if i <= busy_until:
                result = "SKIPPED_POSITION_OPEN"
            else:
                atm = round(signal.spot / step) * step
                plan = dict(
                    is_call=signal.option_type == "CE",
                    offset=signal.strike - atm,
                    risk_frac=1 - signal.stoploss_premium / signal.estimated_premium,
                    reward_frac=signal.target_premium / signal.estimated_premium - 1,
                )
                tr = self._sim(i, plan, signal.iv)
                result = {
                    None: "SKIPPED_NO_FILL",
                    "TARGET": "WIN_TARGET",
                    "STOP": "LOSS_STOP",
                    "TIME": "TIME_EXIT",
                    "EOD": "EOD_EXIT",
                }[tr.exit_reason if tr else None]
            if tr:
                busy_until = tr.exit_idx
                pending_pnl.append((tr.exit_idx, tr.pnl_rs))
                trades.append(
                    {**plan, "i": i, "iv": signal.iv, "res": tr,
                     "day": self.timestamps[i].date()}
                )
            signals.append({"idx": i, "result": result})
            if record:
                self._record_signal(i, state, signal, tr, result, len(signals))
        return signals, trades

    def _record_signal(self, i, state, signal, tr, result, n):
        closes = self.ohlc[3]
        fwd = self._calc_forward(closes, i, signal.option_type)
        max_fav, max_adv = self._calc_extremes(closes, i, signal.option_type, lookforward=30)
        fwd_5 = fwd.get(5, 0)
        direction_ok = int(fwd_5 > 0) if signal.option_type == "CE" else int(fwd_5 < 0)
        best = signal.all_candidates[0] if signal.all_candidates else None
        ts = self.timestamps[i - 1]
        self.conn.execute(
            """INSERT INTO signals
               (timestamp, candle_idx, spot, strike, option_type, bias,
                premium, stoploss, target, confidence, feasibility,
                gamma_theta, survival_minutes, regime, thesis_separation,
                fwd_1, fwd_2, fwd_3, fwd_5, fwd_10, fwd_15, fwd_30,
                max_favorable, max_adverse, entry_premium, exit_premium,
                exit_reason, pnl_rs, costs_rs, r_multiple, direction_correct,
                hit_target, hit_stoploss, result)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                str(ts), i, float(closes[i - 1]), signal.strike, signal.option_type,
                best.moneyness if best else "",
                signal.estimated_premium, signal.stoploss_premium, signal.target_premium,
                signal.confidence,
                best.move_feasibility if best else 0,
                best.gamma_theta_ratio if best else 0,
                signal.survival_minutes, state.regime.value, state.thesis.separation,
                *(fwd.get(k, 0) for k in (1, 2, 3, 5, 10, 15, 30)),
                max_fav, max_adv,
                tr.entry_premium if tr else None,
                tr.exit_premium if tr else None,
                tr.exit_reason if tr else None,
                tr.pnl_rs if tr else None,
                tr.costs_rs if tr else None,
                tr.r_multiple if tr else None,
                direction_ok,
                int(bool(tr) and tr.exit_reason == "TARGET"),
                int(bool(tr) and tr.exit_reason == "STOP"),
                result,
            ),
        )
        marker = GRN if direction_ok else RED
        print(
            f"  {marker}▶ Signal #{n:>3d}{R}  {ts.strftime('%Y-%m-%d %H:%M')}  "
            f"{signal.option_type} {signal.strike:.0f}  spot={float(closes[i - 1]):,.2f}  "
            f"conf={signal.confidence:.0%}  fwd5={fwd_5:+.1f}  {marker}{result}{R}"
        )

    def walk_forward(self, grid: dict, train_days: int = 10, test_days: int = 5) -> dict:
        """Pick the best config on `train_days`, score it on the NEXT `test_days`
        it has never seen, roll forward. Only the out-of-sample numbers count.
        Days are independent here (counters reset daily, no overnight holds),
        so each config is replayed once and its trades sliced by day."""
        keys = list(grid)
        combos = list(itertools.product(*grid.values()))
        print(f"\n{B}{CYN}  WALK-FORWARD — {len(combos)} configs, train {train_days}d / test {test_days}d{R}")

        def make_cfg(combo):
            base = EngineConfig()
            sections = {"trade_filter": {}, "risk": {}}
            for key, val in zip(keys, combo):
                sec, field_name = key.split(".")
                sections[sec][field_name] = val
            return replace(
                base,
                trade_filter=replace(base.trade_filter, **sections["trade_filter"]),
                risk=replace(base.risk, **sections["risk"]),
            )

        by_combo = {cb: self.replay(make_cfg(cb))[1] for cb in combos}
        default_trades = self.replay(EngineConfig())[1]

        def rs(trades, days):
            return [t["res"].r_multiple for t in trades if t["day"] in days]

        def train_score(trades, days):
            r = rs(trades, days)
            return np.mean(r) if len(r) >= 5 else -np.inf

        all_days = sorted({t.date() for t in self.timestamps[self.min_c:]})
        oos, oos_default, picks = [], [], []
        print(f"    {'test window':<25s} {'chosen config':<48s} {'train R':>8s} {'test R':>8s} {'n':>3s}")
        for start in range(train_days, len(all_days), test_days):
            train = set(all_days[start - train_days : start])
            test = set(all_days[start : start + test_days])
            best = max(combos, key=lambda cb: train_score(by_combo[cb], train))
            test_r = rs(by_combo[best], test)
            oos += test_r
            oos_default += rs(default_trades, test)
            picks.append(best)
            label = ", ".join(f"{k.split('.')[1]}={v}" for k, v in zip(keys, best))
            window = f"{min(test)} → {max(test)}"
            tr_s = train_score(by_combo[best], train)
            print(
                f"    {window:<25s} {label:<48s} {tr_s:>+8.3f} "
                f"{(np.mean(test_r) if test_r else 0):>+8.3f} {len(test_r):>3d}"
            )

        def summary(r):
            r = np.array(r)
            if len(r) < 2:
                return 0.0, 0.0, len(r)
            return float(r.mean()), float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))), len(r)

        m, t, n = summary(oos)
        md, td, nd = summary(oos_default)
        most = max(set(picks), key=picks.count) if picks else None
        print(f"\n  {B}Out-of-sample:{R}  walk-forward {m:+.3f}R (t {t:+.2f}, n={n})"
              f"   vs default config {md:+.3f}R (t {td:+.2f}, n={nd})")
        if most:
            print(f"  Most chosen: {dict(zip(keys, most))}  ({picks.count(most)}/{len(picks)} folds)")
        return {"oos_avg_r": m, "oos_t": t, "oos_n": n, "default_oos_avg_r": md,
                "most_chosen": dict(zip(keys, most)) if most else {}}

    def _sim(self, i, plan, iv, is_call=None):
        """Simulate one planned trade entering at bar i (decision on bar i-1)."""
        o, h, lo, c = self.ohlc
        step = self.asset.strike_step
        strike = round(float(c[i - 1]) / step) * step + plan["offset"]
        dte = minutes_to_expiry(
            self.timestamps[i], self.asset.expiry_weekday, self.asset.monthly_expiry
        )
        return simulate(
            o, h, lo, c, i, self.last_idx[i],
            plan["is_call"] if is_call is None else is_call,
            strike, iv, dte, plan["risk_frac"], plan["reward_frac"],
            self.bar_minutes, self.asset.lot_size,
            max_hold_minutes=self.max_hold, iv_path=self.iv_path,
        )

    def _pnl_report(self, trades, min_c, n_random=200, seed=7) -> dict:
        """P&L per 1 lot, plus two baselines that the edge must beat:
        flipped direction at the same times, and same trades at random times."""
        print(f"\n{B}{CYN}{'=' * 80}{R}")
        print(f"{B}{CYN}  SIMULATED P&L — 1 lot, next-bar fills, BS repricing, costs{R}")
        print(f"{B}{CYN}{'=' * 80}{R}")
        if not trades:
            print(f"  {YEL}No filled trades.{R}")
            return {"trades": 0}

        res = [t["res"] for t in trades]
        r = np.array([x.r_multiple for x in res])
        pnl = np.array([x.pnl_rs for x in res])
        eq = np.cumsum(pnl)
        max_dd = float(np.max(np.maximum.accumulate(np.maximum(eq, 0)) - eq))
        wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
        n = len(r)
        t_stat = float(r.mean() / (r.std(ddof=1) / np.sqrt(n))) if n > 1 and r.std() > 0 else 0.0

        # Baseline 1: same moments, opposite side (mirror strike offset)
        flipped = []
        for t in trades:
            mirror = {**t, "offset": -t["offset"]}
            fr = self._sim(t["i"], mirror, t["iv"], is_call=not t["is_call"])
            if fr:
                flipped.append(fr.r_multiple)

        # Baseline 2: same trade plans at random eligible bars (timing skill test)
        eligible = [
            k for k in range(min_c, len(self.timestamps))
            if dtime(9, 30) <= self.timestamps[k].time() <= dtime(15, 5)
            and self.last_idx[k] >= k
        ]
        rng = np.random.default_rng(seed)
        rand_means = []
        for _ in range(n_random):
            rs = []
            for t, k in zip(trades, rng.choice(eligible, size=n, replace=True)):
                rr = self._sim(int(k), t, float(self.iv_at[k]))
                if rr:
                    rs.append(rr.r_multiple)
            if rs:
                rand_means.append(np.mean(rs))
        rand_means = np.array(rand_means)
        p_random = float(np.mean(rand_means >= r.mean())) if len(rand_means) else 1.0

        reasons = {}
        for x in res:
            reasons[x.exit_reason] = reasons.get(x.exit_reason, 0) + 1
        color = GRN if r.mean() > 0 else RED
        print(f"  Trades:            {n}   (lot = {self.asset.lot_size})")
        print(f"  Win rate:          {np.mean(pnl > 0):.1%}")
        print(f"  Avg R / trade:     {color}{r.mean():+.3f}R{R}   (t-stat {t_stat:+.2f})")
        print(f"  Expectancy:        {color}₹{pnl.mean():+,.0f}{R} per trade")
        print(f"  Total P&L:         {color}₹{pnl.sum():+,.0f}{R}   costs ₹{sum(x.costs_rs for x in res):,.0f}")
        print(f"  Profit factor:     {wins / losses:.2f}" if losses > 0 else "  Profit factor:     inf")
        print(f"  Max drawdown:      ₹{max_dd:,.0f}")
        print(f"  Exits:             {reasons}")
        print(f"\n  {B}Baselines (the edge must beat these):{R}")
        if flipped:
            print(f"    Opposite side, same times:  {np.mean(flipped):+.3f}R")
        if len(rand_means):
            print(
                f"    Same trades, random times:  {rand_means.mean():+.3f}R "
                f"(5–95%: {np.percentile(rand_means, 5):+.3f} … {np.percentile(rand_means, 95):+.3f})"
            )
            verdict = GRN + "timing edge" if p_random < 0.05 else YEL + "NOT distinguishable from random timing"
            print(f"    p(random ≥ strategy) = {p_random:.3f}  → {verdict}{R}")
        if n < 30:
            print(f"  {YEL}Fewer than 30 trades: none of these numbers are reliable yet.{R}")
        return {
            "trades": n,
            "avg_r": float(r.mean()),
            "t_stat": t_stat,
            "total_pnl": float(pnl.sum()),
            "max_dd": max_dd,
            "p_vs_random": p_random,
        }

    def _download(self, symbol, interval, days):
        try:
            import yfinance as yf
        except ImportError:
            print(f"{RED}yfinance not installed. Run: pip install yfinance{R}")
            return (None,) * 7

        ticker_sym = SYMBOL_MAP.get(symbol.upper(), f"{symbol}.NS")
        period = PERIOD_MAP.get(interval, "60d")

        print(f"\n  Downloading {ticker_sym} ({interval}) last {period}...")

        try:
            ticker = yf.Ticker(ticker_sym)
            df = ticker.history(period=period, interval=interval)

            if df.empty:
                print(f"{RED}No data returned for {ticker_sym}{R}")
                return (None,) * 7

            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)

            df = df.dropna(subset=["Close"])

            closes = df["Close"].values.astype(np.float64)
            highs = df["High"].values.astype(np.float64)
            lows = df["Low"].values.astype(np.float64)
            opens = df["Open"].values.astype(np.float64)
            volumes = df["Volume"].values.astype(np.float64)
            timestamps = [ts.to_pydatetime() for ts in df.index]

            # Real implied vol for Indian index options: India VIX (30-day NIFTY IV).
            # shortcut: VIX is 30-day IV, weekly ATM IV differs (term structure);
            # swap for per-strike IV once historical option data is available.
            iv = None
            if get_asset(symbol).exchange in ("NSE", "BSE") and symbol.upper() != "RELIANCE":
                vdf = yf.Ticker("^INDIAVIX").history(period=period, interval=interval)
                if not vdf.empty:
                    if vdf.index.tz is not None:
                        vdf.index = vdf.index.tz_localize(None)
                    v = vdf["Close"].reindex(df.index).ffill().bfill()
                    if v.notna().all():
                        iv = v.values.astype(np.float64) / 100.0

            print(f"  Downloaded {len(closes)} candles")
            return closes, highs, lows, opens, volumes, timestamps, iv

        except Exception as e:
            print(f"{RED}Download failed: {e}{R}")
            return (None,) * 7

    def _calc_forward(self, closes, idx, option_type, offsets=(1, 2, 3, 5, 10, 15, 30)):
        base = float(closes[idx - 1])
        result = {}
        for off in offsets:
            fwd_idx = idx + off
            if fwd_idx < len(closes):
                move = float(closes[fwd_idx]) - base
                result[off] = round(move, 2)
            else:
                result[off] = 0.0
        return result

    def _calc_extremes(self, closes, idx, option_type, lookforward=30):
        base = float(closes[idx - 1])
        end = min(idx + lookforward, len(closes))
        if end <= idx:
            return 0.0, 0.0

        future = closes[idx:end]
        moves = future - base

        if option_type == "CE":
            max_favorable = float(np.max(moves))
            max_adverse = float(np.min(moves))
        else:
            max_favorable = float(-np.min(moves))  # down is favorable for PE
            max_adverse = float(-np.max(moves))  # up is adverse for PE

        return round(max_favorable, 2), round(abs(max_adverse), 2)

    def _print_report(self, signals, total_states, symbol, interval, timestamps):
        print(f"\n{B}{CYN}{'=' * 80}{R}")
        print(f"{B}{CYN}  BACKTEST RESULTS — {symbol} ({interval}){R}")
        print(
            f"{B}{CYN}  {timestamps[0].strftime('%Y-%m-%d')} → {timestamps[-1].strftime('%Y-%m-%d')}{R}"
        )
        print(f"{B}{CYN}{'=' * 80}{R}")

        n = len(signals)
        print(f"\n  Total candles analyzed: {total_states}")
        print(f"  Total signals:         {n}")

        if n == 0:
            print(f"\n  {YEL}No signals generated. Engine stayed out of market.{R}")
            print("  This could mean: data too short, or no setups met all 6 gates.\n")
            return {"signals": 0}

        # Load from DB for detailed analysis
        rows = self.conn.execute("SELECT * FROM signals ORDER BY candle_idx").fetchall()

        # Direction accuracy
        correct = sum(1 for r in rows if r["direction_correct"])
        accuracy = correct / n * 100

        # Result breakdown
        results = {}
        for r in rows:
            res = r["result"]
            results[res] = results.get(res, 0) + 1

        # Forward moves
        fwd_moves = {
            "1": [r["fwd_1"] for r in rows],
            "2": [r["fwd_2"] for r in rows],
            "3": [r["fwd_3"] for r in rows],
            "5": [r["fwd_5"] for r in rows],
            "10": [r["fwd_10"] for r in rows],
            "15": [r["fwd_15"] for r in rows],
            "30": [r["fwd_30"] for r in rows],
        }

        # Directional forward (positive = correct direction)
        dir_fwd = []
        for r in rows:
            if r["option_type"] == "CE":
                dir_fwd.append(r["fwd_5"])
            else:
                dir_fwd.append(-r["fwd_5"])

        # CE vs PE breakdown
        ce_signals = [r for r in rows if r["option_type"] == "CE"]
        pe_signals = [r for r in rows if r["option_type"] == "PE"]

        ce_correct = sum(1 for r in ce_signals if r["direction_correct"])
        pe_correct = sum(1 for r in pe_signals if r["direction_correct"])

        # Print
        acc_color = GRN if accuracy > 55 else (RED if accuracy < 45 else YEL)

        print(f"\n  {B}Direction Accuracy:{R}")
        print(f"    Overall:  {acc_color}{B}{accuracy:.1f}%{R}  ({correct}/{n})")

        if ce_signals:
            ce_acc = ce_correct / len(ce_signals) * 100
            ce_color = GRN if ce_acc > 55 else RED
            print(
                f"    CE (Buy): {ce_color}{ce_acc:.1f}%{R}  ({ce_correct}/{len(ce_signals)})"
            )

        if pe_signals:
            pe_acc = pe_correct / len(pe_signals) * 100
            pe_color = GRN if pe_acc > 55 else RED
            print(
                f"    PE (Buy): {pe_color}{pe_acc:.1f}%{R}  ({pe_correct}/{len(pe_signals)})"
            )

        print(f"\n  {B}Result Breakdown:{R}")
        for res, count in sorted(results.items(), key=lambda x: -x[1]):
            pct = count / n * 100
            color = GRN if "WIN" in res else (RED if "LOSS" in res else YEL)
            bar = "█" * int(pct / 3)
            print(
                f"    {color}{res:<18s}{R} {count:>4d}  ({pct:5.1f}%)  {color}{bar}{R}"
            )

        print(f"\n  {B}Average Spot Move After Signal (points):{R}")
        print(
            f"    {'Offset':<8s} {'Avg Move':>10s} {'Correct Dir':>12s} {'Abs Move':>10s}"
        )
        print(f"    {'-' * 44}")
        for label, moves in fwd_moves.items():
            if not moves:
                continue
            avg = np.mean(moves)
            avg_abs = np.mean(np.abs(moves))
            # Directional avg
            dir_m = []
            for i, r in enumerate(rows):
                m = moves[i]
                if r["option_type"] == "PE":
                    m = -m
                dir_m.append(m)
            avg_dir = np.mean(dir_m) if dir_m else 0
            dir_color = GRN if avg_dir > 0 else RED

            print(
                f"    {label + ' candle':<8s} {avg:>+10.2f} {dir_color}{avg_dir:>+12.2f}{R} {avg_abs:>10.2f}"
            )

        # Max favorable / adverse
        avg_fav = np.mean([r["max_favorable"] for r in rows])
        avg_adv = np.mean([r["max_adverse"] for r in rows])
        print(f"\n  {B}Max Move Within 30 Candles After Signal:{R}")
        print(
            f"    Avg max favorable (in signal direction): {GRN}{avg_fav:+.2f}{R} pts"
        )
        print(
            f"    Avg max adverse (against signal):        {RED}{avg_adv:+.2f}{R} pts"
        )
        print(
            f"    Favorable/Adverse ratio:                 {avg_fav / avg_adv:.2f}x"
            if avg_adv > 0
            else ""
        )

        # Confidence vs accuracy
        high_conf = [r for r in rows if r["confidence"] >= 0.6]
        low_conf = [r for r in rows if r["confidence"] < 0.6]

        if high_conf and low_conf:
            hc_acc = (
                sum(1 for r in high_conf if r["direction_correct"])
                / len(high_conf)
                * 100
            )
            lc_acc = (
                sum(1 for r in low_conf if r["direction_correct"]) / len(low_conf) * 100
            )
            print(f"\n  {B}Confidence Calibration:{R}")
            hc_color = GRN if hc_acc > 55 else RED
            lc_color = GRN if lc_acc > 55 else RED
            print(
                f"    High confidence (≥60%): {hc_color}{hc_acc:.1f}%{R} accurate  (n={len(high_conf)})"
            )
            print(
                f"    Low confidence  (<60%): {lc_color}{lc_acc:.1f}%{R} accurate  (n={len(low_conf)})"
            )

        # By regime
        regime_groups = {}
        for r in rows:
            reg = r["regime"]
            if reg not in regime_groups:
                regime_groups[reg] = {"total": 0, "correct": 0}
            regime_groups[reg]["total"] += 1
            if r["direction_correct"]:
                regime_groups[reg]["correct"] += 1

        if len(regime_groups) > 1:
            print(f"\n  {B}Accuracy by Regime:{R}")
            for reg, data in sorted(
                regime_groups.items(), key=lambda x: -x[1]["total"]
            ):
                acc = data["correct"] / data["total"] * 100
                color = GRN if acc > 55 else RED
                print(f"    {reg:<22s} {color}{acc:5.1f}%{R}  (n={data['total']})")

        # Signal list
        print(f"\n  {B}All Signals:{R}")
        print(
            f"    {'#':>3s}  {'Date':>16s}  {'Type':<4s} {'Strike':>7s}  "
            f"{'Spot':>10s}  {'Conf':>5s}  {'Fwd5':>7s}  {'MaxFav':>7s}  {'Result':<16s}"
        )
        print(f"    {'-' * 90}")

        for i, r in enumerate(rows):
            color = GRN if r["direction_correct"] else RED
            print(
                f"    {i + 1:>3d}  {r['timestamp'][:16]:>16s}  "
                f"{r['option_type']:<4s} {r['strike']:>7.0f}  "
                f"{r['spot']:>10.2f}  {r['confidence']:>5.0%}  "
                f"{color}{r['fwd_5']:>+7.1f}{R}  "
                f"{r['max_favorable']:>+7.1f}  "
                f"{color}{r['result']:<16s}{R}"
            )

        print(f"\n{CYN}{'=' * 80}{R}")
        print(f"  Database saved: {self.db_path}")
        print("  Rerun anytime: python -m backtest.real_backtest")
        print(f"{CYN}{'=' * 80}{R}\n")

        self.conn.close()

        return {
            "signals": n,
            "accuracy": accuracy,
            "results": results,
            "avg_fwd_5_directional": float(np.mean(dir_fwd)) if dir_fwd else 0,
        }


def main():
    parser = argparse.ArgumentParser(description="Kairos — Real Data Backtest")
    parser.add_argument("--symbol", type=str, default="NIFTY")
    parser.add_argument(
        "--interval",
        type=str,
        default="2m",
        help="1m (7 days), 2m (60 days), 5m (60 days)",
    )
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument(
        "--walk-forward", action="store_true",
        help="tune key knobs on past days, report only unseen-day results",
    )
    parser.add_argument("--train-days", type=int, default=10)
    parser.add_argument("--test-days", type=int, default=5)

    args = parser.parse_args()

    bt = RealBacktest()
    if not args.walk_forward:
        bt.run(symbol=args.symbol, interval=args.interval, days=args.days)
        return
    if bt.prepare(args.symbol, args.interval, args.days):
        bt.walk_forward(WF_GRID, args.train_days, args.test_days)


# Knobs walk-forward is allowed to tune (everything else stays at config defaults)
WF_GRID = {
    "trade_filter.score_threshold": [40.0, 45.0, 50.0, 55.0],
    "trade_filter.require_big_candle": [True, False],
    "risk.sl_noise_k": [0.0, 1.0, 1.5],
    "risk.sl_move_frac": [0.5, 1.0],
}


if __name__ == "__main__":
    main()
