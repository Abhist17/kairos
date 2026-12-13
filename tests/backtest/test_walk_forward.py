"""prepare -> replay -> walk_forward wiring on synthetic sessions (no network)."""

from datetime import datetime, timedelta

import numpy as np

from backtest.real_backtest import RealBacktest


def _sessions(n_days=4, bars=188, seed=1):
    rng = np.random.default_rng(seed)
    ts, day = [], datetime(2026, 12, 7)  # Monday
    while len({t.date() for t in ts}) < n_days:
        if day.weekday() < 5:
            ts += [day.replace(hour=9, minute=15) + timedelta(minutes=2 * k) for k in range(bars)]
        day += timedelta(days=1)
    n = len(ts)
    c = 24000 + np.cumsum(rng.normal(0, 8, n) + np.sin(np.arange(n) / 15) * 6)
    h, lo = c + np.abs(rng.normal(0, 4, n)), c - np.abs(rng.normal(0, 4, n))
    o = np.roll(c, 1)
    o[0] = c[0]
    return c, h, lo, o, np.zeros(n), ts, np.full(n, 0.13)


def test_walk_forward_runs_end_to_end(tmp_path, monkeypatch):
    bt = RealBacktest(db_path=str(tmp_path / "wf.db"))
    monkeypatch.setattr(bt, "_download", lambda *a: _sessions())
    assert bt.prepare("NIFTY", "2m", 4)
    signals, trades = bt.replay()
    assert all(t["res"].exit_idx <= bt.last_idx[t["i"]] for t in trades)  # never overnight
    out = bt.walk_forward(
        {"trade_filter.score_threshold": [45.0, 60.0]}, train_days=2, test_days=1
    )
    assert "oos_avg_r" in out
