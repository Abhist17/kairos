"""
Kairos — paper trading agent. Real NSE quotes, pretend money. It cannot place a real order.

Same formula as docs/kairos-180-day-backtest.pdf (exit A): buy 1 lot just before the
close, sell at the next open. Buys at the ask and sells at the bid, minus all charges.

    python paper.py            # do whatever is due now (cron runs this, see README)
    python paper.py --status   # balance and every trade so far
"""

import argparse
import subprocess
from datetime import date, datetime, time, timedelta

from dotenv import load_dotenv

from backtest.strategy_lab import COST, LOT, MAX_PREMIUM, every_day_side, overnight_side, pick_real
from data.collectors.nse_live import NSELiveCollector
from data.collectors.telegram import TelegramAlert
from data.storage.trade_tracker import TradeTracker

DB = "data/storage/paper_trades.db"
CAPITAL = 15000.0
SELL_FROM, BUY_FROM, BUY_UNTIL = time(9, 16), time(15, 20), time(15, 30)
LAST_TRIES = (time(9, 30), time(15, 29))  # last cron minute of each window: report a failure


class NotNow(Exception):
    """Nothing can be traded at this moment; the next cron minute tries again."""


def net(trade):
    e, x, q = trade["entry_price"], trade["exit_price"], trade["quantity"]
    return (x - e) * q - COST.round_trip(e, x, q)


def closed_trades(book):
    return [dict(r) for r in book.conn.execute("SELECT * FROM trades WHERE status = 'CLOSED' ORDER BY id")]


def balance(book):
    return CAPITAL + sum(net(t) for t in closed_trades(book))


def live_quotes(nse, expiry, now):
    stamp, quotes = nse.get_option_quotes(expiry)
    if not stamp:
        raise NotNow("NSE did not answer")
    if stamp.date() != now.date() or now - stamp > timedelta(minutes=10):
        raise NotNow(f"NSE prices are from {stamp:%d %b %H:%M}, market closed?")
    return quotes


def sell(book, nse, now, t):
    expiry = date.fromisoformat(t["notes"])
    if now.date() > expiry:
        raise NotNow(f"the {t['strike']:.0f} {t['option_type']} expired on {expiry} before it could be sold; close it by hand")
    bid = live_quotes(nse, expiry, now).get((t["strike"], t["option_type"]), (0, 0, 0))[0]
    if bid <= 0:
        raise NotNow("no buyer for the option yet")
    book.log_exit(t["id"], bid, "open" if now.time() <= time(9, 30) else "late")
    done = closed_trades(book)[-1]
    return (f"PAPER SOLD NIFTY {t['strike']:.0f} {t['option_type']} at Rs {bid:.2f} (bought {t['entry_price']:.2f})\n"
            f"Result Rs {net(done):+,.0f} after charges. Balance Rs {balance(book):,.0f}")


def buy(book, nse, now):
    day, expiries = nse.get_day_range(), [e for e in nse.get_expiries() if e > now.date()]
    if not day or len(expiries) < 2:
        raise NotNow("NSE did not answer")
    expiry, cash = expiries[1], balance(book)
    quotes = live_quotes(nse, expiry, now)
    side = every_day_side(*day)
    opt = "CE" if side > 0 else "PE"
    asks = {k: (ask,) for k, (bid, ask, volume) in quotes.items() if bid > 0 and volume > 500}
    strike = pick_real(asks, opt, 0, min(MAX_PREMIUM, (cash - 50) / LOT))
    if strike is None:
        raise NotNow(f"no {opt} to buy between Rs 10 and Rs {MAX_PREMIUM:.0f} with Rs {cash:,.0f}")
    ask = asks[strike, opt][0]
    book.log_entry("NIFTY", strike, opt, ask, 0, 0, notes=expiry.isoformat(), quantity=LOT)
    kind = "Strong close" if overnight_side(*day[:3]) else "Weak day (no tested edge)"
    return (f"PAPER BOUGHT 1 lot NIFTY {strike:.0f} {opt}, expiry {expiry:%d %b}, at Rs {ask:.2f}\n"
            f"{kind}. Cost Rs {ask * LOT:,.0f} of Rs {cash:,.0f}. Sells at the next open.")


def step(book, nse, now):
    """Sell what was bought on an earlier day, then buy near the close. -> messages"""
    out, today = [], now.date().isoformat()
    if not SELL_FROM <= now.time() < BUY_UNTIL:
        return out
    for t in book.get_open_trades():
        if t["entry_time"][:10] < today:
            out.append(sell(book, nse, now, t))
    if now.time() >= BUY_FROM and not book.get_session_trades(today):
        out.append(buy(book, nse, now))
    return out


def status(book):
    print(f"{'bought':10s}  {'option':9s} {'expiry':10s} {'buy':>7s} {'sell':>7s} {'P&L Rs':>8s} {'balance':>9s}")
    cash = CAPITAL
    for t in closed_trades(book):
        cash += net(t)
        print(f"{t['entry_time'][:10]}  {t['strike']:.0f} {t['option_type']}  {t['notes']} {t['entry_price']:7.2f} "
              f"{t['exit_price']:7.2f} {net(t):+8,.0f} {cash:9,.0f}  {t['exit_reason']}")
    for t in book.get_open_trades():
        print(f"{t['entry_time'][:10]}  {t['strike']:.0f} {t['option_type']}  {t['notes']} {t['entry_price']:7.2f}    open")
    print(f"Started Rs {CAPITAL:,.0f}, now Rs {cash:,.0f} ({cash - CAPITAL:+,.0f})")


def tell(text):
    print(f"{datetime.now():%Y-%m-%d %H:%M} {text}", flush=True)
    try:
        subprocess.run(["notify-send", "Kairos paper trading", text], check=False, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass  # no desktop: the log and Telegram still have it
    TelegramAlert().send(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    book = TradeTracker(DB)
    if ap.parse_args().status:
        return status(book)
    load_dotenv()
    now = datetime.now()
    try:
        for message in step(book, NSELiveCollector(), now):
            tell(message)
    except NotNow as e:
        print(f"{now:%Y-%m-%d %H:%M} waiting: {e}", flush=True)
        if now.weekday() < 5 and now.time().replace(second=0, microsecond=0) in LAST_TRIES:
            tell(f"Paper trade skipped: {e}")


if __name__ == "__main__":
    main()
