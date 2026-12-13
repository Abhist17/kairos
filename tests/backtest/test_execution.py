"""Trade simulator: fills, exits, costs."""

import numpy as np

from backtest.execution import simulate

S = 24000.0


def _run(o, h, lo, c, **kw):
    args = dict(i=0, last_idx=len(o) - 1, is_call=True, strike=S, iv=0.12,
                dte_minutes=750, risk_frac=0.3, reward_frac=0.6, bar_minutes=2, qty=65)
    args.update(kw)
    return simulate(np.array(o), np.array(h), np.array(lo), np.array(c), **args)


def test_flat_market_loses_to_theta_and_costs():
    flat = [S] * 20
    r = _run(flat, flat, flat, flat)
    assert r.exit_reason == "TIME" and r.pnl_rs < 0 and r.costs_rs > 0


def test_rally_hits_target():
    up = [S + 40 * k for k in range(10)]
    r = _run(up, [p + 20 for p in up], up, up)
    assert r.exit_reason == "TARGET" and r.r_multiple > 1


def test_both_levels_in_one_bar_takes_stop():
    r = _run([S, S], [S + 400, S], [S - 400, S], [S, S])
    assert r.exit_reason == "STOP" and r.exit_idx == 0 and r.pnl_rs < 0


def test_iv_crush_hurts_long_option():
    flat = [S] * 10
    const = _run(flat, flat, flat, flat, risk_frac=0.9, reward_frac=5)
    crush = _run(flat, flat, flat, flat, risk_frac=0.9, reward_frac=5,
                 iv_path=np.linspace(0.12, 0.08, 10))
    assert crush.pnl_rs < const.pnl_rs
