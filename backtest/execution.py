"""
Kairos — option trade simulator for backtests.

Fills at the NEXT bar's open (never at the signal bar's close), then walks
bar by bar repricing the option with Black-Scholes on the bar's worst/best
spot. If stop and target are both touched inside one bar, the STOP is taken
(we cannot know the order, so assume the worse one). Gaps through a level
fill at the bar's open. Forced exit at max hold or the session cut-off.

IV: pass `iv_path` (one IV per bar, e.g. India VIX) to reprice along the
real IV path, so IV crush/spikes hit P&L. Without it IV is held at entry.
"""

from dataclasses import dataclass

from engine.options.greeks import bs


@dataclass(frozen=True)
class CostModel:
    """Indian index options, per round trip. Rates change: check your broker's."""

    brokerage_per_order: float = 20.0
    stt_sell_pct: float = 0.0015  # 0.15% of sell-side premium (since 1 Apr 2026)
    exchange_pct: float = 0.0003503  # NSE options txn charge on premium turnover
    sebi_pct: float = 0.000001  # ₹10 per crore
    stamp_buy_pct: float = 0.00003
    gst_pct: float = 0.18  # on brokerage + exchange + SEBI
    slippage_pts: float = 0.5  # per side, option premium points

    def round_trip(self, entry: float, exit_: float, qty: int) -> float:
        buy, sell = entry * qty, exit_ * qty
        brokerage = 2 * self.brokerage_per_order
        txn = (buy + sell) * self.exchange_pct
        sebi = (buy + sell) * self.sebi_pct
        return (
            brokerage
            + sell * self.stt_sell_pct
            + txn
            + sebi
            + buy * self.stamp_buy_pct
            + self.gst_pct * (brokerage + txn + sebi)
        )


@dataclass
class TradeResult:
    entry_idx: int
    exit_idx: int
    entry_premium: float  # incl. slippage
    exit_premium: float  # incl. slippage
    exit_reason: str  # TARGET | STOP | TIME | EOD
    pnl_rs: float  # after costs
    costs_rs: float
    risk_rs: float  # ₹ lost if the stop fills exactly
    r_multiple: float


def simulate(
    opens,
    highs,
    lows,
    closes,
    i: int,
    last_idx: int,
    is_call: bool,
    strike: float,
    iv: float,
    dte_minutes: float,
    risk_frac: float,
    reward_frac: float,
    bar_minutes: float,
    qty: int,
    max_hold_minutes: float = 30.0,
    cost: CostModel = CostModel(),
    iv_path=None,
) -> TradeResult | None:
    """Enter at opens[i]; exit no later than bar last_idx (session cut-off).

    risk_frac / reward_frac: stop and target distance as a fraction of the
    entry premium (stop = premium * (1 - risk_frac), as a broker order would be).
    """
    if i > last_idx or i >= len(opens) or iv <= 0 or risk_frac <= 0:
        return None

    def vol(j):  # IV known at bar j (decision uses the previous bar's close)
        return float(iv_path[max(0, j - 1)]) if iv_path is not None else iv

    mid0 = bs(float(opens[i]), strike, vol(i), dte_minutes, is_call).price
    if mid0 < 1.0:
        return None
    stop = mid0 * (1 - risk_frac)
    target = mid0 * (1 + reward_frac)

    exit_mid, reason, j = mid0, "EOD", i
    for j in range(i, last_idx + 1):
        m_start = max(1.0, dte_minutes - (j - i) * bar_minutes)
        m_end = max(1.0, m_start - bar_minutes)
        worst = float(lows[j] if is_call else highs[j])
        best = float(highs[j] if is_call else lows[j])
        v_open, v_end = vol(j), vol(j + 1)
        p_open = bs(float(opens[j]), strike, v_open, m_start, is_call).price
        if bs(worst, strike, v_end, m_end, is_call).price <= stop:
            exit_mid, reason = min(stop, p_open), "STOP"
            break
        if bs(best, strike, v_end, m_end, is_call).price >= target:
            exit_mid, reason = max(target, p_open), "TARGET"
            break
        exit_mid = bs(float(closes[j]), strike, v_end, m_end, is_call).price
        if (j - i + 1) * bar_minutes >= max_hold_minutes:
            reason = "TIME"
            break

    entry = mid0 + cost.slippage_pts
    exit_fill = max(0.0, exit_mid - cost.slippage_pts)
    costs = cost.round_trip(entry, exit_fill, qty)
    pnl = (exit_fill - entry) * qty - costs
    risk = (entry - stop) * qty
    return TradeResult(
        entry_idx=i,
        exit_idx=j,
        entry_premium=round(entry, 2),
        exit_premium=round(exit_fill, 2),
        exit_reason=reason,
        pnl_rs=round(pnl, 2),
        costs_rs=round(costs, 2),
        risk_rs=round(risk, 2),
        r_multiple=round(pnl / risk, 3) if risk > 0 else 0.0,
    )
