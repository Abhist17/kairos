"""
Kairos Engine — Black-Scholes pricing, greeks and expiry clock.

Time convention: TRADING time. One year = 252 days x 375 minutes.
`minutes` is trading minutes to expiry, theta is returned PER TRADING
MINUTE, so `theta_per_min * minutes_held` is the expected decay of a hold.
Mixing calendar days (365) with trading minutes (375/day) misprices
short-dated options badly, which is why everything goes through here.
"""

import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

TRADING_MIN_PER_DAY = 375
TRADING_MIN_PER_YEAR = 252 * TRADING_MIN_PER_DAY
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)

# NSE F&O weekday holidays. Expiry falling on one moves to the previous trading day.
# shortcut: one year hardcoded (checked against actual NSE trading days to 18 Dec 2026);
# add next year's circular each December.
NSE_HOLIDAYS = frozenset(
    date.fromisoformat(d)
    for d in (
        "2026-01-15", "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31", "2026-04-03",
        "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26", "2026-09-14",
        "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24", "2026-12-25",
    )
)


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in NSE_HOLIDAYS


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    theta_per_min: float  # negative for a long option
    vega: float  # price change per 1.00 of vol (0.01 vol -> vega/100)


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs(
    spot: float,
    strike: float,
    iv: float,
    minutes: float,
    is_call: bool,
    r: float = 0.0,
) -> Greeks:
    """European Black-Scholes. iv is annualised (0.12 = 12%)."""
    if minutes <= 0 or iv <= 0 or spot <= 0 or strike <= 0:
        intrinsic = max(0.0, spot - strike) if is_call else max(0.0, strike - spot)
        if is_call:
            delta = 1.0 if spot > strike else 0.0
        else:
            delta = -1.0 if spot < strike else 0.0
        return Greeks(intrinsic, delta, 0.0, 0.0, 0.0)

    t = minutes / TRADING_MIN_PER_YEAR
    sq = iv * math.sqrt(t)
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t) / sq
    d2 = d1 - sq
    disc = math.exp(-r * t)
    pdf = _npdf(d1)
    decay = -spot * pdf * iv / (2.0 * math.sqrt(t))

    if is_call:
        price = spot * _ncdf(d1) - strike * disc * _ncdf(d2)
        delta = _ncdf(d1)
        theta_yr = decay - r * strike * disc * _ncdf(d2)
    else:
        price = strike * disc * _ncdf(-d2) - spot * _ncdf(-d1)
        delta = _ncdf(d1) - 1.0
        theta_yr = decay + r * strike * disc * _ncdf(-d2)

    return Greeks(
        price=max(price, 0.0),
        delta=delta,
        gamma=pdf / (spot * sq),
        theta_per_min=theta_yr / TRADING_MIN_PER_YEAR,
        vega=spot * pdf * math.sqrt(t),
    )


def _session_minutes_left(now: datetime) -> float:
    """Trading minutes left today from `now` (0 outside Mon-Fri / after close)."""
    if not is_trading_day(now.date()):
        return 0.0
    open_dt = datetime.combine(now.date(), MARKET_OPEN)
    close_dt = datetime.combine(now.date(), MARKET_CLOSE)
    start = max(now.replace(tzinfo=None), open_dt)
    return max(0.0, (close_dt - start).total_seconds() / 60.0)


def next_expiry(now: datetime, weekday: int = 1, monthly: bool = False) -> datetime:
    """Next expiry at 15:30. weekday: Mon=0 .. Thu=3. monthly = last such weekday.
    A holiday expiry moves to the previous trading day."""
    naive = now.replace(tzinfo=None)
    day = naive.date()
    for _ in range(45):
        is_expiry_day = day.weekday() == weekday and (
            not monthly or (day + timedelta(days=7)).month != day.month
        )
        if is_expiry_day:
            actual = day
            while not is_trading_day(actual):
                actual -= timedelta(days=1)
            expiry_dt = datetime.combine(actual, MARKET_CLOSE)
            if expiry_dt > naive:
                return expiry_dt
        day += timedelta(days=1)
    raise ValueError("no expiry found within 45 days")


def minutes_to_expiry(now: datetime, weekday: int = 1, monthly: bool = False) -> float:
    """Trading minutes from `now` to the next expiry (Mon-Fri sessions only)."""
    naive = now.replace(tzinfo=None)
    expiry = next_expiry(naive, weekday, monthly)
    if expiry.date() == naive.date():
        return max(1.0, _session_minutes_left(naive))
    total = _session_minutes_left(naive)
    day = naive.date() + timedelta(days=1)
    while day <= expiry.date():
        if is_trading_day(day):
            total += TRADING_MIN_PER_DAY
        day += timedelta(days=1)
    return max(1.0, total)
