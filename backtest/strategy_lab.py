"""
Kairos — strategy lab: test many simple strategies on REAL NIFTY option prices.

Account model: buy 2 lots (130 qty) of the priciest strike that costs <= Rs 100
(so <= Rs 13,000 per trade), nearest weekly expiry, all charges + slippage.

Two kinds of test:
  daily    entry and exit are the option's real traded open / close (bhavcopy)
  intraday signals come from real hourly NIFTY bars; the option is priced between
           its real open and real close that day (IV solved from both, interpolated)
           and clamped to its real low / high. `validate()` measures the error.

Rules fixed before looking at results: design = before 2026, holdout = 2026.

Usage:
    python -m data.collectors.nse_bhavcopy      # once: real option prices
    python -m backtest.strategy_lab                                  # full backtest
    python -m backtest.strategy_lab --from 2026-01-01 --lots 1       # every trade in a period
    python -m backtest.strategy_lab --from 2026-01-01 --days 180 --every-day
    python -m backtest.strategy_lab --from 2026-01-01 --days 180 --every-day --target 8 --stop 3
    python -m backtest.strategy_lab --signal HIGH LOW LAST           # at ~15:15 daily
    python -m backtest.strategy_lab --signal HIGH LOW LAST PREVCLOSE # always gives a trade

Winner: "overnight close-strength" (see overnight_side / run_overnight).
"""

import argparse
import sqlite3
from datetime import date, datetime, time, timedelta
from functools import cached_property

import numpy as np
import pandas as pd

from backtest.execution import CostModel
from data.collectors.nse_bhavcopy import DB, fetch_spot, update
from engine.options.greeks import NSE_HOLIDAYS, bs, is_trading_day, next_expiry

LOT = 65
QTY = 2 * LOT
MAX_PREMIUM = 100.0
HOLDOUT = "2026-01-01"
COST = CostModel()
# Best formula for the same cash in every trade (no compounding), see docs/kairos-flat-15000-backtest.pdf
FLAT = {"threshold": 0.7, "max_premium": 110.0, "budget": 15000.0}


def implied_vol(price, fwd, strike, minutes, is_call):
    """Bisection; None if the price is outside no-arbitrage bounds."""
    lo, hi = 0.01, 3.0
    if not bs(fwd, strike, lo, minutes, is_call).price < price < bs(fwd, strike, hi, minutes, is_call).price:
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        if bs(fwd, strike, mid, minutes, is_call).price < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def net_pnl(entry, exit_, qty=QTY):
    """Rs after slippage and all charges for a long option round trip."""
    e, x = entry + COST.slippage_pts, max(0.0, exit_ - COST.slippage_pts)
    return (x - e) * qty - COST.round_trip(e, x, qty)


class Day:
    """One trading day: hourly spot bars + real option OHLC of the nearest expiry."""

    def __init__(self, day, bars, chain, expiry, days_to_expiry):
        self.day, self.bars, self.expiry, self.dte = day, bars, expiry, days_to_expiry
        self.chain = chain  # {(strike, "CE"/"PE"): (open, high, low, close, last)}

    def minutes_left(self, t):
        return max(1.0, self.dte * 375 + 375 - t)

    def _basis(self, spot, idx):
        """Forward minus spot from put-call parity on the 5 strikes nearest spot."""
        ks = sorted({k for k, _ in self.chain if (k, "CE") in self.chain and (k, "PE") in self.chain},
                    key=lambda k: abs(k - spot))[:5]
        return float(np.median([k + self.chain[k, "CE"][idx] - self.chain[k, "PE"][idx] for k in ks])) - spot

    @cached_property
    def basis(self):
        return self._basis(self.bars[0][1], 0), self._basis(self.bars[-1][4], 3)

    def price(self, strike, opt, spot, t):
        """Option price t minutes after 09:15, anchored to its real open and close."""
        o, h, lo, c = self.chain[strike, opt][:4]
        call, w = opt == "CE", min(1.0, t / 375)
        b0, b1 = self.basis
        iv0 = implied_vol(o, self.bars[0][1] + b0, strike, self.minutes_left(0), call)
        iv1 = None
        if self.dte > 0:  # IV is meaningless at the expiry close
            iv1 = implied_vol(c, self.bars[-1][4] + b1, strike, self.minutes_left(375), call)
        iv0, iv1 = iv0 or iv1, iv1 or iv0
        if iv0 is None:
            return None
        p = bs(spot + b0 * (1 - w) + b1 * w, strike, iv0 * (1 - w) + iv1 * w, self.minutes_left(t), call).price
        return min(max(p, lo), h)

    def pick(self, opt, spot, t):
        """Priciest strike with premium <= MAX_PREMIUM at time t. -> (strike, price)"""
        best = None
        for k, kind in self.chain:
            if kind != opt or abs(k - spot) > 0.04 * spot:
                continue
            p = self.chain[k, opt][0] if t == 0 else self.price(k, opt, spot, t)
            if p and 10 <= p <= MAX_PREMIUM and (best is None or p > best[1]):
                best = (k, p)
        return best


def load(db=DB):
    """Refresh hourly/daily spot (Yahoo keeps only 730 days of 1h, so we store it)."""
    import yfinance as yf

    con = sqlite3.connect(db)
    for table, interval, period in (("spot1h", "1h", "730d"), ("spot1d", "1d", "max")):
        for sym, name in (("^NSEI", "nifty"), ("^INDIAVIX", "vix")):
            df = yf.Ticker(sym).history(period=period, interval=interval)
            if df.empty:
                continue
            df.index = df.index.tz_localize(None)
            rows = [(name, str(ts), *map(float, r)) for ts, r in
                    zip(df.index, df[["Open", "High", "Low", "Close"]].values) if not np.isnan(r).any()]
            con.execute(f"CREATE TABLE IF NOT EXISTS {table} (sym, ts, open, high, low, close, PRIMARY KEY (sym, ts))")
            con.executemany(f"INSERT OR REPLACE INTO {table} VALUES (?,?,?,?,?,?)", rows)
    # Yahoo misses special weekend sessions (Budget Sunday, Diwali): take them from NSE
    for (day,) in con.execute("SELECT DISTINCT day FROM opt WHERE day NOT IN "
                              "(SELECT substr(ts, 1, 10) FROM spot1d WHERE sym='nifty')").fetchall():
        ohlc = fetch_spot(date.fromisoformat(day))
        if ohlc:
            con.execute("INSERT INTO spot1d VALUES ('nifty',?,?,?,?,?)", (f"{day} 00:00:00", *ohlc))
    con.commit()

    opt = pd.read_sql("SELECT day, expiry, strike, opt, open, high, low, close, last FROM opt WHERE contracts > 500", con)
    h1 = pd.read_sql("SELECT ts, open, high, low, close FROM spot1h WHERE sym='nifty' ORDER BY ts", con)
    d1 = pd.read_sql("SELECT * FROM spot1d ORDER BY ts", con)
    con.close()

    d1["day"] = d1.ts.str[:10]
    daily = d1[d1.sym == "nifty"].set_index("day")[["open", "high", "low", "close"]]
    daily["vix"] = d1[d1.sym == "vix"].set_index("day").close
    daily["vix"] = daily.vix.ffill()

    trade_days = sorted(opt.day.unique())
    closed = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(trade_days[0], trade_days[-1])]
    closed = sorted(set(closed) - set(trade_days) | {d.isoformat() for d in NSE_HOLIDAYS if d.isoformat() > trade_days[-1]})

    bars = {}
    for ts, o, h, lo, c in h1.itertuples(index=False):
        t = pd.Timestamp(ts)
        bars.setdefault(ts[:10], []).append(((t.hour - 9) * 60 + t.minute - 15, o, h, lo, c))

    chains = {}
    for (day, expiry), g in opt.groupby(["day", "expiry"]):
        chains.setdefault(day, {})[expiry] = {
            (r.strike, r.opt): (r.open, r.high, r.low, r.close, r.last) for r in g.itertuples()
        }

    def dte(day, expiry):
        return int(np.busday_count(day, expiry, holidays=closed))

    return daily, bars, chains, dte


def make_days(bars, chains, dte):
    """Days with a full hourly session and a liquid nearest-expiry chain."""
    out = []
    for day in sorted(set(bars) & set(chains)):
        if len(bars[day]) != 7 or bars[day][0][0] != 0:
            continue  # special / partial sessions
        expiry = min(chains[day])
        out.append(Day(day, bars[day], chains[day][expiry], expiry, dte(day, expiry)))
    return out


def validate(days):
    """Model vs reality: price the option at the day's spot extreme, compare with its
    real high. This is the only number that says how far to trust intraday tests."""
    err = []
    for d in days:
        for opt, col in (("CE", 2), ("PE", 3)):
            got = d.pick(opt, d.bars[0][1], 0)
            if not got:
                continue
            ext = max(d.bars, key=lambda b: b[2]) if opt == "CE" else min(d.bars, key=lambda b: b[3])
            real = o, h, lo, c = d.chain[got[0], opt][:4]
            d.chain[got[0], opt] = (o, 1e9, 0, c)  # lift the clamp for an honest test
            p = d.price(got[0], opt, ext[col], ext[0] + 30)
            d.chain[got[0], opt] = real
            if p:
                err.append((p - h) / h)
    return np.array(err)


# ---------------------------------------------------------------- intraday signals
# signal(day, prev, ctx) -> (direction +1/-1, entry_bar, stop_spot or None) or None
# Entry is at the OPEN of entry_bar; only earlier bars may be used.

def orb(stop_at):
    def f(d, prev, ctx):
        hi, lo = d.bars[0][2], d.bars[0][3]
        for i in range(1, 5):  # breakout must close by 14:15
            c = d.bars[i][4]
            if c > hi:
                return 1, i + 1, (hi + lo) / 2 if stop_at == "mid" else lo
            if c < lo:
                return -1, i + 1, (hi + lo) / 2 if stop_at == "mid" else hi
    return f


def momentum(bar, ref, k, sign=1):
    """At the open of `bar`, if the move since `ref` exceeds k x the VIX-implied
    daily move, trade with it (sign=1) or against it (sign=-1)."""
    def f(d, prev, ctx):
        base = d.bars[0][1] if ref == "open" else prev.close
        move = d.bars[bar - 1][4] - base
        need = k * prev.close * prev.vix / 100 / np.sqrt(252)
        if abs(move) > need:
            return int(np.sign(move)) * sign, bar, base if sign == 1 else None
    return f


def pd_break(d, prev, ctx):
    for i in range(0, 5):
        c = d.bars[i][4]
        if c > prev.high:
            return 1, i + 1, prev.high - 0.3 * (prev.high - prev.low)
        if c < prev.low:
            return -1, i + 1, prev.low + 0.3 * (prev.high - prev.low)


def inside_squeeze(d, prev, ctx):
    """First-hour breakout, only after a narrow-range day (range < 0.7 x 10-day mean)."""
    return orb("mid")(d, prev, ctx) if prev.high - prev.low < 0.7 * ctx.rng10 else None


def trend_orb(d, prev, ctx):
    """First-hour breakout only in the direction of the 20-day trend."""
    s = orb("mid")(d, prev, ctx)
    return s if s and s[0] == (1 if prev.close > ctx.sma20 else -1) else None


INTRADAY = {
    "ORB 1h, stop mid-range": orb("mid"),
    "ORB 1h, stop far side": orb("far"),
    "ORB after narrow day": inside_squeeze,
    "ORB with 20d trend": trend_orb,
    "Prev-day high/low break": pd_break,
    "10:15 momentum (any)": momentum(1, "prev", 0.0),
    "10:15 momentum (strong)": momentum(1, "prev", 0.5),
    "12:15 momentum (strong)": momentum(3, "open", 0.5),
    "14:15 momentum (any)": momentum(5, "prev", 0.0),
    "14:15 momentum (strong)": momentum(5, "prev", 0.5),
    "10:15 fade (strong)": momentum(1, "prev", 0.5, -1),
    "12:15 fade (strong)": momentum(3, "open", 0.5, -1),
}


def run_intraday(days, daily, signal):
    ctx_all = pd.DataFrame({"sma20": daily.close.rolling(20).mean(),
                            "rng10": (daily.high - daily.low).rolling(10).mean()})
    pos = {d: i for i, d in enumerate(daily.index)}
    out = []
    for d in days:
        i = pos.get(d.day)
        if not i or i < 21:
            continue
        s = signal(d, daily.iloc[i - 1], ctx_all.iloc[i - 1])
        if not s:
            continue
        side, b, stop = s
        opt = "CE" if side > 0 else "PE"
        t0, spot0 = d.bars[b][0], d.bars[b][1]
        got = d.pick(opt, spot0, t0)
        if not got:
            continue
        strike, entry = got
        t1, spot1 = d.bars[6][0], d.bars[6][1]  # time exit at 15:15
        for t, o, h, lo, c in d.bars[b:6]:
            if stop is not None and (lo <= stop if side > 0 else h >= stop):
                # gap through the stop fills at the bar open; time = mid-bar
                spot1, t1 = (min(stop, o) if side > 0 else max(stop, o)), t + 30
                break
        exit_ = d.price(strike, opt, spot1, t1)
        out.append((d.day, net_pnl(entry, exit_), (spot1 - spot0) * side, entry, d.dte))
    return pd.DataFrame(out, columns=["day", "pnl", "spot_pts", "entry", "dte"])


# ---------------------------------------------------------------- daily, 100% real prices

def pick_real(chain, opt, idx, cap=MAX_PREMIUM):
    ks = [(v[idx], k) for (k, kind), v in chain.items() if kind == opt and 10 <= v[idx] <= cap]
    return max(ks)[1] if ks else None


def run_daily(daily, chains, dte, side_fn, entry, hold):
    """entry 'open' -> exit same close; entry 'close' -> exit `hold` days later at the
    real open ('overnight', hold=0) or real close."""
    tdays = [d for d in sorted(chains) if d in daily.index]
    ind = indicators(daily)
    out = []
    for i, day in enumerate(tdays[:-max(1, hold)]):
        row = ind.loc[day]
        side = side_fn(row)
        if not side:
            continue
        opt = "CE" if side > 0 else "PE"
        exit_day = day if entry == "open" else tdays[i + max(1, hold)]
        exps = [e for e in sorted(chains[day]) if e >= exit_day and (entry == "open" or e > day)]
        if not exps:
            continue
        exp = exps[0]
        k = pick_real(chains[day][exp], opt, 0 if entry == "open" else 3)
        x = chains[exit_day].get(exp, {}).get((k, opt)) if k else None
        if x is None:
            continue
        e = chains[day][exp][k, opt][0 if entry == "open" else 3]
        out_px = x[3] if entry == "open" or hold else x[0]
        sp0 = daily.open[day] if entry == "open" else daily.close[day]
        sp1 = daily.close[exit_day] if entry == "open" or hold else daily.open[exit_day]
        out.append((day, net_pnl(e, out_px), (sp1 - sp0) * side, e, dte(day, exp)))
    return pd.DataFrame(out, columns=["day", "pnl", "spot_pts", "entry", "dte"])


def indicators(daily):
    x = daily.copy()
    x["prev_close"] = x.close.shift(1)
    x["gap"] = (x.open / x.prev_close - 1) * 100
    x["loc"] = (x.close - x.low) / (x.high - x.low).replace(0, np.nan)  # where it closed in its range
    x["sma20"], x["sma200"] = x.close.rolling(20).mean(), x.close.rolling(200).mean()
    x["hi20"], x["lo20"] = x.high.shift(1).rolling(20).max(), x.low.shift(1).rolling(20).min()
    ch = x.close.diff()
    up = ch.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    dn = (-ch.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    x["rsi2"] = 100 * up / (up + dn)
    return x


DAILY = {  # name: (side_fn(row of that day), entry, hold days)
    "Always CE, open->close": (lambda r: 1, "open", 0),
    "Always PE, open->close": (lambda r: -1, "open", 0),
    "Gap >0.4% follow, open->close": (lambda r: np.sign(r.gap) if abs(r.gap) > 0.4 else 0, "open", 0),
    "Gap >0.4% fade, open->close": (lambda r: -np.sign(r.gap) if abs(r.gap) > 0.4 else 0, "open", 0),
    "Always CE overnight": (lambda r: 1, "close", 0),
    "Strong close follow, overnight": (lambda r: 1 if r["loc"] > 0.8 else -1 if r["loc"] < 0.2 else 0, "close", 0),
    "Strong close fade, overnight": (lambda r: -1 if r["loc"] > 0.8 else 1 if r["loc"] < 0.2 else 0, "close", 0),
    "20-day breakout, hold 3d": (lambda r: 1 if r.close > r.hi20 else -1 if r.close < r.lo20 else 0, "close", 3),
    "RSI2 dip buy in uptrend, hold 2d": (lambda r: 1 if r.rsi2 < 10 and r.close > r.sma200 else 0, "close", 2),
    "RSI2 pop short in downtrend, hold 2d": (lambda r: -1 if r.rsi2 > 90 and r.close < r.sma200 else 0, "close", 2),
}


# ---------------------------------------------------------------- the winner

def overnight_side(high, low, last, threshold=0.8):
    """+1 (buy call) if NIFTY ends in the top 20% of its day range, -1 (buy put) in
    the bottom 20%, else 0. Next open continues that way: every period since 2007."""
    if high <= low:
        return 0
    loc = (last - low) / (high - low)
    return 1 if loc > threshold else -1 if loc < 1 - threshold else 0


def every_day_side(high, low, last, prev_close):
    """Strong-close rule, else follow today's move, so there is a trade every day.
    The extra weak-day trades have no proven edge (2022-26: t = 0.7)."""
    return overnight_side(high, low, last) or (1 if last >= prev_close else -1)


def exit_levels(entry, equity, qty, target, stop):
    """Option prices that gain `target` / lose `stop` (fractions of the account) AFTER costs."""
    cost = -net_pnl(entry + 0.5, entry - 0.5, qty)
    return entry + (target * equity + cost) / qty, entry - max(0.0, stop * equity - cost) / qty


def exit_fill(ohlc, up, down, path=()):
    """Sell with a limit at `up` and a stop-loss at `down`. -> (price, reason)
    An open beyond a level fills at the open: no stop works on an overnight gap.
    path = hourly (low, high) of the option, used only when the day touched both
    levels; if that cannot settle the order, the stop is counted."""
    o, h, lo, c = ohlc[:4]
    if o >= up:
        return o, "gap up"
    if o <= down:
        return o, "gap down"
    if h >= up and lo <= down:
        for low, high in path:
            if low <= down:
                break
            if high >= up:
                return up, "target"
        return down, "stop"
    return (up, "target") if h >= up else (down, "stop") if lo <= down else (c, "close")


def option_path(day, strike, opt):
    """Modelled hourly (low, high) of an option on a Day with real hourly NIFTY bars."""
    out = []
    for t, _, hi, lo, _ in day.bars:
        a, b = (lo, hi) if opt == "CE" else (hi, lo)
        low, high = day.price(strike, opt, a, t + 30), day.price(strike, opt, b, t + 30)
        if low is None or high is None:
            return []
        out.append((low, high))
    return out


def flat_qty(budget, price):
    """Most whole lots `budget` can buy, keeping 1 pt slippage and Rs 60 of charges in hand."""
    return LOT * int((budget - 60) // ((price + 1) * LOT))


def run_overnight(daily, bars, chains, dte, at_1515=False, qty=QTY, every_day=False, capital=None,
                  target=None, stop=None, threshold=0.8, max_premium=MAX_PREMIUM, budget=None):
    """Buy at the end of the day, sell at the next open. Contract: the SECOND-nearest
    weekly (less decay per night than the nearest), priciest strike <= MAX_PREMIUM.

    Entry: real last trade where NSE publishes it (since Jul 2024), else official
    close. at_1515=True decides and buys at 15:15 instead (model entry price).
    Exit: real opening trade. 1 pt slippage per side: the open is wide.
    every_day=True trades every session (see every_day_side). With `capital`, the account
    is tracked and a cheaper strike is bought when it cannot pay for a Rs 100 one.
    target + stop (fractions of the account, needs capital): hold through the next day
    until one is hit, else sell at that day's close.
    budget: spend up to this much on every trade, whatever happened before (see FLAT)."""
    tdays, out = sorted(chains), []
    prev_close, equity = daily.close.shift(1), capital
    for day, nxt in zip(tdays[:-1], tdays[1:]):
        if day not in daily.index or nxt not in daily.index:
            continue
        b = bars.get(day, [])
        full = len(b) == 7 and b[0][0] == 0
        exps = [e for e in sorted(chains[day]) if e > day]
        if len(exps) < 2 or (at_1515 and not full):
            continue
        chain = chains[day][exps[1]]
        real_last = full and any(v[4] == v[4] and v[4] for v in chain.values())
        if at_1515:
            spot = b[6][1]
            hi, lo = max(spot, *(x[2] for x in b[:6])), min(spot, *(x[3] for x in b[:6]))
        elif real_last:
            hi, lo, spot = max(x[2] for x in b), min(x[3] for x in b), b[6][4]
        else:
            hi, lo, spot = daily.high[day], daily.low[day], daily.close[day]
        side = every_day_side(hi, lo, spot, prev_close[day]) if every_day else overnight_side(hi, lo, spot, threshold)
        if not side:
            continue
        opt = "CE" if side > 0 else "PE"
        if at_1515:
            got = Day(day, b, chain, exps[1], dte(day, exps[1])).pick(opt, spot, 360)
        else:
            idx = 4 if real_last else 3
            # keep 1 pt slippage + Rs 50 charges in hand
            cap = max_premium if capital is None else min(max_premium, (equity - 50) / qty - 1)
            k = pick_real(chain, opt, idx, cap)
            got = (k, chain[k, opt][idx]) if k else None
        x = chains[nxt].get(exps[1], {}).get((got[0], opt)) if got else None
        if x:
            sell, why = x[0], "open"
            if budget:
                qty = flat_qty(budget, got[1])
            if target is not None:
                up, down = exit_levels(got[1], equity, qty, target, stop)
                path, nb = [], bars.get(nxt, [])
                if x[1] >= up and x[2] <= down and len(nb) == 7 and nb[0][0] == 0:
                    path = option_path(Day(nxt, nb, chains[nxt][exps[1]], exps[1], dte(nxt, exps[1])), got[0], opt)
                sell, why = exit_fill(x, up, down, path)
            pnl = net_pnl(got[1] + 0.5, sell - 0.5, qty)
            equity = None if capital is None else equity + pnl
            out.append((day, pnl, (daily.open[nxt] - spot) * side,
                        got[1], dte(day, exps[1]), sell, got[0], opt, exps[1], equity, nxt, why, qty))
    return pd.DataFrame(out, columns=["day", "pnl", "spot_pts", "entry", "dte", "exit", "strike", "opt", "expiry",
                                      "equity", "sold", "why", "qty"])


def six_month_table(daily, bars, chains, dte, lots, capital, every_day, target=None, stop=None):
    """Same account, restarted every January and July and run for 180 days."""
    print(f"\nRs {capital:,.0f}, {lots} lot(s), {'a trade EVERY day' if every_day else 'strong closes only'}, 180 days from each start:")
    print("start       trades     final Rs   profit Rs  lowest Rs")
    for start in pd.date_range(min(chains)[:7] + "-01", max(chains), freq="6MS"):
        until = str((start + pd.Timedelta(days=180)).date())
        part = {d: c for d, c in chains.items() if str(start.date()) <= d <= until}
        eq = np.r_[capital, run_overnight(daily, bars, part, dte, qty=lots * LOT, every_day=every_day, capital=capital,
                                           target=target, stop=stop).equity]
        note = "  (still running)" if until > max(chains) else ""
        print(f"{start.date()}  {len(eq) - 1:5d}  {eq[-1]:11,.0f} {eq[-1] - capital:+11,.0f} {eq.min():10,.0f}{note}")


def report(start, end, lots, capital, every_day=False, target=None, stop=None):
    """Trade-by-trade backtest between two dates; the last sale is on or before `end`."""
    con = sqlite3.connect(DB)
    have = con.execute("SELECT name FROM sqlite_master WHERE name='opt'").fetchone()
    newest = have and con.execute("SELECT max(day) FROM opt").fetchone()[0]
    con.close()
    print("Updating real option prices from NSE ...")
    update(date.fromisoformat(newest or "2022-01-01"), date.today())
    daily, bars, chains, dte = load()
    part = {d: c for d, c in chains.items() if start <= d <= end}
    df = run_overnight(daily, bars, part, dte, qty=lots * LOT, every_day=every_day, capital=capital, target=target, stop=stop)
    sessions = len(part)
    if df.empty:
        print(f"No trades between {start} and {end} (data covers {min(chains)} to {max(chains)}).")
        return

    print(f"\n{'bought':10s}  {'option':14s} {'expiry':10s} {'buy':>7s} {'sell':>7s} {'P&L Rs':>9s} {'account':>10s}  sold at")
    for r in df.itertuples():
        print(f"{r.day}  {r.strike:6.0f} {r.opt:7s} {r.expiry} {r.entry:7.2f} {r.exit:7.2f} {r.pnl:+9,.0f} {r.equity:10,.0f}  {r.why}")

    t = df
    print(f"\n{start} to {min(end, max(chains))}: {sessions} trading days, {len(t)} trades")
    if t.equity.iloc[-1] < (11 * LOT * lots + 50):
        print(f"ACCOUNT EMPTY: after {t.day.iloc[-1]} it could not buy even a Rs 10 option.")
    print("\nmonth     trades  win%    P&L Rs")
    for m, g in t.groupby(t.day.str[:7]):
        print(f"{m}   {len(g):5d}  {100 * (g.pnl > 0).mean():3.0f}%  {g.pnl.sum():+9,.0f}")
    eq = np.r_[capital, t.equity]
    best = t.pnl.sort_values(ascending=False)
    print(f"\nLots            {lots} ({lots * LOT} qty), after all charges and 1 pt slippage per side")
    print(f"Account         Rs {capital:,.0f} -> Rs {eq[-1]:,.0f}  ({eq[-1] - capital:+,.0f})")
    print(f"Win rate        {100 * (t.pnl > 0).mean():.0f}%   average win {t.pnl[t.pnl > 0].mean():+,.0f}   average loss {t.pnl[t.pnl <= 0].mean():+,.0f}")
    print(f"Average trade   Rs {t.pnl.mean():+,.0f}   best {best.iloc[0]:+,.0f}   worst {best.iloc[-1]:+,.0f}")
    print(f"Lowest account  Rs {eq.min():,.0f}   biggest fall from a peak Rs {(np.maximum.accumulate(eq) - eq).max():,.0f}")
    print(f"Without the 3 best trades the total is Rs {best.iloc[3:].sum():+,.0f}")
    six_month_table(daily, bars, chains, dte, lots, capital, every_day, target, stop)


def account_risk(df, lots, start=15000.0, years=1.0, n=4000, seed=1):
    """Bootstrap a year of trades (blocks of 5) from `start`. df.pnl must be for QTY.
    Returns (P(cannot afford the next trade), median end equity, P(end > start))."""
    trades = df[["pnl", "entry"]].values
    per_year = len(df) / (pd.Timestamp(df.day.max()) - pd.Timestamp(df.day.min())).days * 365
    rng, stuck, ends = np.random.default_rng(seed), 0, []
    for _ in range(n):
        eq = start
        for j in (rng.integers(0, len(trades) - 5, int(per_year * years / 5))[:, None] + np.arange(5)).ravel():
            pnl, entry = trades[j]
            if eq < entry * LOT * lots:
                stuck += 1
                break
            eq += pnl * lots * LOT / QTY
        ends.append(eq)
    return stuck / n, float(np.median(ends)), float(np.mean(np.array(ends) > start))


def signal(high, low, last, capital, prev_close=None, now=None):
    """Tonight's plan from NIFTY's day high / low / last price (run at ~15:15).
    With yesterday's close it always gives a trade (every_day_side)."""
    if not 0 < low <= last <= high:
        raise ValueError("need 0 < LOW <= LAST <= HIGH")
    now = now or datetime.now()
    if not is_trading_day(now.date()):
        return "Market closed today. NO TRADE."
    strong = overnight_side(high, low, last)
    side = every_day_side(high, low, last, prev_close) if prev_close else strong
    loc = (last - low) / (high - low) if high > low else 0.5
    if not side:
        return f"Close at {loc:.0%} of day range (need >80% or <20%). NO TRADE."
    tomorrow = datetime.combine(now.date() + timedelta(days=1), time(0, 0))
    expiry = next_expiry(next_expiry(tomorrow) + timedelta(minutes=1))
    # 2 lots only once a losing streak cannot stop you from trading (see account_risk)
    lots = 2 if capital >= 40000 else 1
    opt = "CALL (CE)" if side > 0 else "PUT (PE)"
    weak = "" if strong else "WEAK DAY: no proven edge, trade only because you asked for one every day.\n"
    return weak + (
        f"Close at {loc:.0%} of day range -> BUY {lots} lot NIFTY {opt}, expiry {expiry:%d %b %Y}\n"
        f"  Strike : the most expensive one with premium <= Rs {MAX_PREMIUM:.0f} (limit order)\n"
        f"  Cost   : up to Rs {MAX_PREMIUM * LOT * lots:,.0f}. All of it is at risk overnight; no stop works on a gap.\n"
        f"  Exit   : sell at the next open, 09:15-09:20, win or lose."
    )


def tstat(x):
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else 0.0


def table(results):
    print(f"\n{'':38s} {'------- design (before 2026) -------':>42s}   {'------ holdout (2026, unseen) ------':>40s}")
    print(f"{'strategy':38s} {'n':>5s} {'win%':>5s} {'Rs/trade':>9s} {'t':>6s} {'spot pts':>9s}   {'n':>5s} {'win%':>5s} {'Rs/trade':>9s} {'t':>6s} {'spot pts':>9s}")
    for name, df in sorted(results.items(), key=lambda kv: -tstat(kv[1][kv[1].day < HOLDOUT].pnl)):
        line = f"{name:38s}"
        for part in (df[df.day < HOLDOUT], df[df.day >= HOLDOUT]):
            if len(part):
                line += f" {len(part):5d} {100 * (part.pnl > 0).mean():5.0f} {part.pnl.mean():+9.0f} {tstat(part.pnl):+6.2f} {part.spot_pts.mean():+9.1f}  "
        print(line)


def main():
    daily, bars, chains, dte = load()
    days = make_days(bars, chains, dte)
    print(f"options: {min(chains)} -> {max(chains)} ({len(chains)} days, real prices)")
    print(f"hourly:  {days[0].day} -> {days[-1].day} ({len(days)} full sessions)")
    e = validate(days)
    print(f"intraday pricing check vs real option highs: median error {np.median(e):+.1%}, "
          f"typical size {np.median(np.abs(e)):.1%}  (n={len(e)})")
    results = {f"[D] {n}": run_daily(daily, chains, dte, *a) for n, a in DAILY.items()}
    results |= {f"[H] {n}": run_intraday(days, daily, f) for n, f in INTRADAY.items()}
    table(results)

    print("\nWINNER: overnight close-strength, next weekly expiry, 2 lots, 1 pt slippage/side")
    win = run_overnight(daily, bars, chains, dte)
    rows = [("all", win), *win.groupby(win.day.str[:4]), ("decided 15:15 (2024+)", run_overnight(daily, bars, chains, dte, True))]
    for name, g in rows:
        print(f"  {name:22s} n={len(g):4d}  win {100 * (g.pnl > 0).mean():3.0f}%  Rs/trade {g.pnl.mean():+6.0f}  "
              f"t {tstat(g.pnl):+.2f}  total {g.pnl.sum():+9,.0f}  worst {g.pnl.min():+7,.0f}")
    best = win.pnl.sort_values(ascending=False)
    month = win.groupby(win.day.str[:7]).pnl.sum()
    print(f"  without its 5 best trades: Rs {best.iloc[5:].mean():+.0f}/trade;  profitable months {100 * (month > 0).mean():.0f}%, worst month {month.min():+,.0f}")
    for lots in (1, 2):
        for start in (15000, 40000):
            stuck, med, up = account_risk(win, lots, start)
            print(f"  Rs {start:,} with {lots} lot(s), 1 year: {stuck:4.0%} chance you can't afford the next trade, "
                  f"{up:4.0%} chance of ending up, median end Rs {med:,.0f}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--signal", nargs="+", type=float, metavar="PRICE", help="HIGH LOW LAST [PREVCLOSE]")
    ap.add_argument("--capital", type=float, default=15000)
    ap.add_argument("--from", dest="start", type=date.fromisoformat, metavar="YYYY-MM-DD")
    ap.add_argument("--to", dest="end", type=date.fromisoformat, metavar="YYYY-MM-DD")
    ap.add_argument("--days", type=int, help="run this many calendar days from --from")
    ap.add_argument("--every-day", action="store_true", help="force one trade every trading day")
    ap.add_argument("--lots", type=int, default=1, choices=range(1, 21), metavar="N")
    ap.add_argument("--target", type=float, metavar="PCT", help="take profit, %% of the account (needs --stop)")
    ap.add_argument("--stop", type=float, metavar="PCT", help="stop-loss, %% of the account (needs --target)")
    a = ap.parse_args()
    if (a.target is None) != (a.stop is None) or min(a.target or 1, a.stop or 1) <= 0:
        ap.error("--target and --stop go together and must be above 0")
    if a.signal and len(a.signal) not in (3, 4):
        ap.error("--signal needs HIGH LOW LAST, plus PREVCLOSE if you want a trade every day")
    if a.signal:
        print(signal(*a.signal[:3], a.capital, *a.signal[3:]))
    elif a.start:
        end = a.end or (a.start + timedelta(days=a.days) if a.days else date.today())
        report(a.start.isoformat(), end.isoformat(), a.lots, a.capital, a.every_day,
               a.target and a.target / 100, a.stop and a.stop / 100)
    else:
        main()
