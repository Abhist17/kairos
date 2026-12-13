"""
Kairos Engine — Strike Selector V4

Prices every candidate with real Black-Scholes in trading time
(engine.options.greeks), with the actual minutes to expiry.

Exits are tied to the UNDERLYING, not to a flat % of premium:
  stop   = option value if spot moves `sl_move_frac * expected_move` against us
  target = option value if spot moves `expected_move` in our favour
both repriced after `hold_minutes` of decay. R:R is whatever that gives;
trades below `min_rr` are rejected.

gamma_theta_ratio = convexity gain of the expected move / decay over the hold
                  = 0.5 * gamma * move^2 / (|theta_per_min| * hold_minutes)
  > 1  -> the move's gamma P&L alone out-earns theta over the hold.
"""

from dataclasses import dataclass
from engine.core.enums import MarketBias
import math

from engine.options.greeks import TRADING_MIN_PER_YEAR, bs


@dataclass
class StrikeCandidate:
    strike: float
    option_type: str
    moneyness: str
    estimated_premium: float
    estimated_delta: float
    estimated_gamma: float
    estimated_theta: float
    move_feasibility: float
    gamma_theta_ratio: float
    theta_survival_minutes: float
    gamma_per_rupee: float
    score: float


@dataclass
class TradeSignal:
    action: str
    symbol: str
    strike: float
    option_type: str
    spot: float
    estimated_premium: float
    stoploss_premium: float
    target_premium: float
    risk_reward: float
    survival_minutes: float
    confidence: float
    reason: str
    all_candidates: list[StrikeCandidate]
    delta: float = 0.0
    iv: float = 0.0
    dte_minutes: float = 0.0
    lots: int = 0  # filled by the signal generator's risk manager
    quantity: int = 0
    max_loss: float = 0.0  # ₹ at stop, for `quantity`


class StrikeSelector:
    def __init__(
        self,
        strike_step: float = 50.0,
        n_candidates: int = 8,
        min_survival: float = 5.0,
        hold_minutes: float = 15.0,
        sl_move_frac: float = 0.5,
        min_rr: float = 1.2,
        sl_noise_k: float = 0.0,
    ):
        self.sl_noise_k = sl_noise_k
        self.strike_step = strike_step
        self.n_candidates = n_candidates
        self.min_survival = min_survival
        self.hold_minutes = hold_minutes
        self.sl_move_frac = sl_move_frac
        self.min_rr = min_rr

    def select(
        self,
        spot: float,
        bias: MarketBias,
        expected_move: float,
        iv: float = 0.15,
        dte_minutes: float = 375.0,
        regime_confidence: float = 0.5,
        thesis_separation: float = 0.0,
        symbol: str = "NIFTY",
    ) -> TradeSignal | None:

        if bias == MarketBias.NEUTRAL or iv <= 0 or dte_minutes <= 0:
            return None

        option_type = "CE" if bias == MarketBias.BULLISH else "PE"
        atm = round(spot / self.strike_step) * self.strike_step

        candidates = []
        for i in range(-2, self.n_candidates):
            step = i * self.strike_step
            strike = atm + step if option_type == "CE" else atm - step
            if strike <= 0:
                continue
            cand = self._evaluate(
                spot, strike, option_type, expected_move, iv, dte_minutes
            )
            if cand:
                candidates.append(cand)

        if not candidates:
            return None

        # gamma-per-rupee has no natural scale: rank it against the chain
        best_gpr = max(c.gamma_per_rupee for c in candidates) or 1.0
        for c in candidates:
            c.score = round(c.score + 0.15 * c.gamma_per_rupee / best_gpr, 4)

        candidates.sort(key=lambda c: c.score, reverse=True)
        best = candidates[0]

        if best.theta_survival_minutes < self.min_survival:
            return None

        is_call = option_type == "CE"
        sign = 1.0 if is_call else -1.0
        later = max(1.0, dte_minutes - self.hold_minutes)
        # A stop inside normal noise gets hit by noise: floor it at k x 1-sd hold move
        noise = spot * iv * math.sqrt(self.hold_minutes / TRADING_MIN_PER_YEAR)
        sl_move = max(self.sl_move_frac * expected_move, self.sl_noise_k * noise)
        sl_spot = spot - sign * sl_move
        tgt_spot = spot + sign * expected_move
        sl_premium = bs(sl_spot, best.strike, iv, later, is_call).price
        target_premium = bs(tgt_spot, best.strike, iv, later, is_call).price

        risk = best.estimated_premium - sl_premium
        reward = target_premium - best.estimated_premium
        if risk <= 0 or reward <= 0:
            return None
        rr = reward / risk
        if rr < self.min_rr:
            return None

        confidence = min(
            1.0,
            (
                0.25 * min(best.move_feasibility, 2.0) / 2.0
                + 0.20 * min(best.gamma_theta_ratio / 1.5, 1.0)
                + 0.20 * regime_confidence
                + 0.20 * min(thesis_separation / 0.3, 1.0)
                + 0.15 * best.gamma_per_rupee / best_gpr
            ),
        )

        reason = (
            f"{best.moneyness} ₹{best.estimated_premium:.0f}, "
            f"feas={best.move_feasibility:.2f}, "
            f"γ/θ={best.gamma_theta_ratio:.2f}, dte={dte_minutes:.0f}m"
        )

        return TradeSignal(
            action="BUY",
            symbol=symbol,
            strike=best.strike,
            option_type=option_type,
            spot=spot,
            estimated_premium=round(best.estimated_premium, 2),
            stoploss_premium=round(sl_premium, 2),
            target_premium=round(target_premium, 2),
            risk_reward=round(rr, 2),
            survival_minutes=round(best.theta_survival_minutes, 1),
            confidence=round(confidence, 3),
            reason=reason,
            all_candidates=candidates[:5],
            delta=best.estimated_delta,
            iv=iv,
            dte_minutes=dte_minutes,
        )

    def _evaluate(self, spot, strike, option_type, expected_move, iv, dte_minutes):
        distance = abs(spot - strike)
        if distance / spot > 0.04:
            return None

        itm_amount = spot - strike if option_type == "CE" else strike - spot
        if abs(itm_amount) < self.strike_step * 0.5:
            moneyness = "ATM"
        elif itm_amount > 0:
            moneyness = "ITM"
        elif distance <= self.strike_step * 1.5:
            moneyness = "OTM1"
        elif distance <= self.strike_step * 2.5:
            moneyness = "OTM2"
        else:
            moneyness = "OTM3"

        g = bs(spot, strike, iv, dte_minutes, option_type == "CE")
        premium = max(g.price, 0.5)
        decay_per_min = abs(g.theta_per_min)

        needed = max(1.0, -itm_amount)  # points to reach the strike (1 if ITM/ATM)
        move_feas = min(expected_move / needed, 5.0)

        hold_decay = decay_per_min * self.hold_minutes
        convexity = 0.5 * g.gamma * expected_move**2
        gt_ratio = convexity / hold_decay if hold_decay > 1e-10 else 999.0

        edge = premium * 0.10
        survival = edge / decay_per_min if decay_per_min > 1e-10 else 9999.0

        # gamma_per_rupee term (0.15) is added in select(), relative to the chain
        score = (
            0.30 * min(move_feas / 2.0, 1.0)
            + 0.25 * min(gt_ratio / 1.5, 1.0)
            + 0.15 * min(survival / 20, 1.0)
            + 0.15 * (1.0 if moneyness in ("ATM", "OTM1") else 0.5)
        )

        return StrikeCandidate(
            strike=strike,
            option_type=option_type,
            moneyness=moneyness,
            estimated_premium=round(premium, 2),
            estimated_delta=round(abs(g.delta), 4),
            estimated_gamma=round(g.gamma, 6),
            estimated_theta=round(g.theta_per_min, 4),
            move_feasibility=round(move_feas, 3),
            gamma_theta_ratio=round(gt_ratio, 3),
            theta_survival_minutes=round(min(survival, 9999), 1),
            gamma_per_rupee=g.gamma / premium,
            score=round(score, 4),
        )
