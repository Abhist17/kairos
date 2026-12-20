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
    call = lab.signal(25800, 25600, 25790, 15000, fri)
    assert "BUY 1 lot NIFTY CALL" in call and "29 Dec 2026" in call  # 2nd weekly, not 22 Dec
    assert "BUY 2 lot NIFTY PUT" in lab.signal(25800, 25600, 25610, 50000, fri)
    assert "NO TRADE" in lab.signal(25800, 25600, 25700, 15000, fri)
    assert "closed" in lab.signal(25800, 25600, 25790, 15000, datetime(2026, 12, 19, 15, 15))
    with pytest.raises(ValueError):
        lab.signal(25600, 25800, 25700, 15000, fri)


def test_account_path_skips_unaffordable_trades():
    df = pd.DataFrame({"entry": [100.0, 100.0, 50.0], "pnl": [-4000.0, 9999.0, 1000.0]})
    path = lab.account_path(df, 1, 10000)  # 6000 left < 6500 needed, then 3250 is fine
    assert path[0] == 6000 and pd.isna(path[1]) and path[2] == 7000
