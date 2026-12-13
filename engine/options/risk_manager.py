"""
Kairos Engine — Risk Manager

Calculates position size based on account size and max risk per trade.
Prevents blowing up on a single trade.

Usage:
    rm = RiskManager(account_size=100000)
    size = rm.calculate(premium=150, sl_premium=105, lot_size=65)
    # → 0 lots, rejected: 1 lot risks (150-105)*65 = ₹2925 > 3% of 1L
"""

from dataclasses import dataclass
from engine.core.config import RiskConfig


@dataclass
class PositionSize:
    lots: int
    quantity: int  # lots * lot_size
    risk_per_lot: float  # (premium - SL) * lot_size
    total_risk: float  # risk_per_lot * lots
    total_premium: float  # premium * quantity
    risk_pct: float  # total_risk / account_size * 100
    approved: bool
    reason: str


class RiskManager:
    def __init__(self, config: RiskConfig | None = None):
        self.config = config or RiskConfig()

    def calculate(
        self,
        premium: float,
        sl_premium: float,
        lot_size: int = 25,
    ) -> PositionSize:
        cfg = self.config

        risk_per_unit = premium - sl_premium
        if risk_per_unit <= 0:
            return PositionSize(
                lots=0,
                quantity=0,
                risk_per_lot=0,
                total_risk=0,
                total_premium=0,
                risk_pct=0,
                approved=False,
                reason="SL >= premium (invalid)",
            )

        risk_per_lot = risk_per_unit * lot_size
        max_risk = cfg.account_size * cfg.max_risk_pct
        max_lots_by_risk = int(max_risk / risk_per_lot) if risk_per_lot > 0 else 0

        max_capital = cfg.account_size * cfg.max_premium_pct
        premium_per_lot = premium * lot_size
        max_lots_by_capital = (
            int(max_capital / premium_per_lot) if premium_per_lot > 0 else 0
        )

        # Never round up to 1 lot: if one lot breaks the limit, the trade is rejected.
        lots = min(max_lots_by_risk, max_lots_by_capital)
        quantity = lots * lot_size
        total_risk = risk_per_lot * lots
        total_premium = premium * quantity
        risk_pct = total_risk / cfg.account_size * 100

        approved = lots >= 1
        if approved:
            reason = "OK"
        elif max_lots_by_risk < 1:
            reason = f"1 lot risks ₹{risk_per_lot:,.0f} > max ₹{max_risk:,.0f}"
        else:
            reason = f"1 lot costs ₹{premium_per_lot:,.0f} > max ₹{max_capital:,.0f}"

        return PositionSize(
            lots=lots,
            quantity=quantity,
            risk_per_lot=round(risk_per_lot, 2),
            total_risk=round(total_risk, 2),
            total_premium=round(total_premium, 2),
            risk_pct=round(risk_pct, 2),
            approved=approved,
            reason=reason,
        )
