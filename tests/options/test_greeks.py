"""Black-Scholes and expiry-clock checks."""

from datetime import datetime

import pytest

from engine.options.greeks import (
    TRADING_MIN_PER_YEAR,
    bs,
    minutes_to_expiry,
    next_expiry,
)

ONE_YEAR = TRADING_MIN_PER_YEAR


def test_textbook_call_value():
    # S=K=100, vol 20%, 1y, r=0 -> 7.9656
    assert bs(100, 100, 0.20, ONE_YEAR, True).price == pytest.approx(7.9656, abs=1e-3)


def test_put_call_parity_zero_rate():
    c = bs(24000, 24100, 0.13, 900, True)
    p = bs(24000, 24100, 0.13, 900, False)
    assert c.price - p.price == pytest.approx(24000 - 24100, abs=1e-6)
    assert c.delta - p.delta == pytest.approx(1.0, abs=1e-9)


def test_theta_matches_finite_difference():
    g = bs(24000, 24000, 0.12, 750, True)
    later = bs(24000, 24000, 0.12, 749, True)
    assert later.price - g.price == pytest.approx(g.theta_per_min, rel=0.01)


def test_expired_is_intrinsic():
    assert bs(24100, 24000, 0.12, 0, True).price == 100
    assert bs(24100, 24000, 0.12, 0, False).price == 0


def test_expiry_clock_weekly_tuesday():
    mon = datetime(2026, 12, 14, 10, 0)  # Monday
    assert next_expiry(mon) == datetime(2026, 12, 15, 15, 30)
    assert minutes_to_expiry(mon) == 330 + 375
    tue_after_close = datetime(2026, 12, 15, 15, 45)
    assert next_expiry(tue_after_close) == datetime(2026, 12, 22, 15, 30)


def test_expiry_day_counts_only_remaining_session():
    assert minutes_to_expiry(datetime(2026, 12, 15, 15, 0)) == 30


def test_monthly_last_tuesday():
    assert next_expiry(datetime(2026, 12, 1, 16, 0), monthly=True) == datetime(
        2026, 12, 29, 15, 30
    )


def test_holiday_expiry_moves_to_previous_day():
    # Tue 2026-11-24 is a holiday -> expiry Mon 2026-11-23
    assert next_expiry(datetime(2026, 11, 20, 10, 0)) == datetime(2026, 11, 23, 15, 30)
    # Fri 2026-12-25 holiday is skipped when counting: Thu 24th 15:00 -> Tue 29th
    assert minutes_to_expiry(datetime(2026, 12, 24, 15, 0)) == 30 + 375 * 2  # Mon 28 + Tue 29
