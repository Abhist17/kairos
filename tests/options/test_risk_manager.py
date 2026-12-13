"""Risk manager must reject, never round up to 1 lot."""

from engine.core.config import RiskConfig
from engine.options.risk_manager import RiskManager


def test_rejects_when_one_lot_exceeds_risk():
    rm = RiskManager(RiskConfig(account_size=15000, max_risk_pct=0.03))
    size = rm.calculate(premium=100, sl_premium=80, lot_size=65)  # ₹1300 risk > ₹450
    assert not size.approved and size.lots == 0 and size.total_risk == 0


def test_sizes_within_limit():
    rm = RiskManager(RiskConfig(account_size=500000, max_risk_pct=0.02, max_premium_pct=0.5))
    size = rm.calculate(premium=100, sl_premium=80, lot_size=65)  # ₹1300/lot, max ₹10000
    assert size.approved and size.lots == 7 and size.total_risk <= 10000
