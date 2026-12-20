"""Strategy lab: pricing anchors, overnight rule, no lookahead, signal text."""

from datetime import datetime

import pandas as pd
import pytest

from backtest import strategy_lab as lab
from engine.options.greeks import bs


def test_implied_vol_round_trip():
    p = bs(24000, 24100, 0.14, 1000, True).price
    assert lab.implied_vol(p, 24000, 24100, 1000, True) == pytest.approx(0.14, abs=1e-4)


def test_overnight_side():
    assert lab.overnight_side(100, 0, 81) == 1
    assert lab.overnight_side(100, 0, 19) == -1
    assert lab.overnight_side(100, 0, 50) == 0
    assert lab.overnight_side(100, 100, 100) == 0


def _world(next_open):
    daily = pd.DataFrame(
        {"open": [100.0, 110.0], "high": [110.0, 120.0], "low": [100.0, 105.0], "close": [109.0, 118.0]},
        index=["2023-01-02", "2023-01-03"],
    )
    near = {(100.0, "CE"): (50, 60, 40, 55, None)}
    nxt = {(100.0, "CE"): (70, 90, 60, 80, None), (90.0, "CE"): (140, 150, 120, 130, None)}
    after = {(100.0, "CE"): (next_open, 130, 80, 100, None)}
    chains = {"2023-01-02": {"2023-01-05": near, "2023-01-12": nxt}, "2023-01-03": {"2023-01-12": after}}
    return daily, {}, chains, lambda a, b: 7


def test_overnight_uses_second_expiry_premium_cap_and_next_open():
    r = lab.run_overnight(*_world(next_open=95))
    assert len(r) == 1 and r.entry[0] == 80  # 2nd expiry; 130 strike is over the Rs 100 cap
    assert r.pnl[0] == pytest.approx(lab.net_pnl(80.5, 94.5))
    assert 0 < r.pnl[0] < (95 - 80) * lab.QTY  # costs and slippage are charged


def test_signal_plan():
    fri = datetime(2026, 12, 18, 15, 15)
    call = lab.signal(25800, 25600, 25790, 15000, now=fri)
    assert "BUY 1 lot NIFTY CALL" in call and "29 Dec 2026" in call  # 2nd weekly, not 22 Dec
    assert "BUY 2 lot NIFTY PUT" in lab.signal(25800, 25600, 25610, 50000, now=fri)
    assert "NO TRADE" in lab.signal(25800, 25600, 25700, 15000, now=fri)
    assert "closed" in lab.signal(25800, 25600, 25790, 15000, now=datetime(2026, 12, 19, 15, 15))
    assert "WEAK DAY" in lab.signal(25800, 25600, 25700, 15000, 25650, now=fri)
    with pytest.raises(ValueError):
        lab.signal(25600, 25800, 25700, 15000, now=fri)


def test_every_day_side_always_trades():
    assert lab.every_day_side(100, 0, 90, 95) == 1  # strong close wins over a down day
    assert lab.every_day_side(100, 0, 50, 45) == 1 and lab.every_day_side(100, 0, 50, 55) == -1


def test_small_account_buys_a_cheaper_strike_or_stops():
    daily, bars, chains, dte = _world(next_open=95)
    chains["2023-01-02"]["2023-01-12"][110.0, "CE"] = (30, 40, 20, 30, None)
    chains["2023-01-03"]["2023-01-12"][110.0, "CE"] = (35, 40, 20, 30, None)
    rich = lab.run_overnight(daily, bars, chains, dte, qty=65, capital=15000)
    poor = lab.run_overnight(daily, bars, chains, dte, qty=65, capital=3000)
    assert rich.entry[0] == 80 and poor.entry[0] == 30
    assert poor.equity[0] == pytest.approx(3000 + poor.pnl[0])
    assert lab.run_overnight(daily, bars, chains, dte, qty=65, capital=500).empty
