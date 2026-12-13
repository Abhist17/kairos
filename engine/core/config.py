"""Kairos Engine — Config tuned for aggressive scalp entries."""

from dataclasses import dataclass, field
from engine.core.enums import MarketRegime


@dataclass(frozen=True)
class RegimeConfig:
    lookback: int = 20
    vol_percentile_window: int = 100
    efficiency_ratio_trend: float = 0.55
    efficiency_ratio_chop: float = 0.25
    persistence_trend: float = 0.65
    persistence_chop: float = 0.45
    atr_contraction_threshold: float = 0.70
    bbw_percentile_compressed: float = 20.0
    vol_percentile_exhaustion: float = 75.0
    efficiency_exhaustion_ceiling: float = 0.50
    entropy_chaotic: float = 0.95
    entropy_trending: float = 0.75
    min_confidence: float = 0.40


@dataclass(frozen=True)
class TradeFilterConfig:
    opening_range_skip_minutes: int = 15
    market_open_hour: int = 9
    market_open_minute: int = 15
    signal_cooldown_minutes: int = 10

    # Accept TREND_EXPANSION + TREND_EXHAUSTION
    # Exhaustion still has direction — scalpers profit from it
    allowed_regimes: tuple = (
        MarketRegime.TREND_EXPANSION,
        MarketRegime.TREND_EXHAUSTION,
        MarketRegime.COMPRESSION,
    )

    confirmation_candles: int = 2
    min_thesis_separation: float = 0.20

    # Signal generator score gate (0-100) and pre-filters.
    # 45 / big-candle off / sl_noise_k 1.0 = what walk-forward picked out-of-sample
    # on NIFTY Sep-Dec 2026 (2m and 5m, India VIX IV). Re-run --walk-forward on new data.
    score_threshold: float = 45.0
    min_day_range_pts: float = 50.0  # skip quiet days
    require_big_candle: bool = False  # last bar must be > big_candle_mult x avg bar
    big_candle_mult: float = 1.2


@dataclass(frozen=True)
class RiskConfig:
    account_size: float = 15000.0
    max_risk_pct: float = 0.03
    max_premium_pct: float = 0.50
    # Exits, in UNDERLYING terms (priced into premium by Black-Scholes)
    hold_minutes: float = 15.0  # planned hold used to price SL/target
    max_hold_minutes: float = 30.0  # forced time exit
    sl_move_frac: float = 0.5  # stop = this x expected move against us...
    sl_noise_k: float = 1.0  # ...but at least k x IV-implied 1-sd move over the hold
    min_rr: float = 1.2


@dataclass(frozen=True)
class DisciplineConfig:
    max_trades_per_day: int = 2
    hard_max_trades: int = 3
    daily_loss_limit: float = 1200.0
    prime_start_hour: int = 13
    prime_start_minute: int = 0
    prime_end_hour: int = 15
    prime_end_minute: int = 0
    opening_avoid_minutes: int = 30
    closing_avoid_minutes: int = 10
    consecutive_loss_warning: int = 2
    detect_revenge_trades: bool = True


@dataclass(frozen=True)
class EngineConfig:
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    trade_filter: TradeFilterConfig = field(default_factory=TradeFilterConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    discipline: DisciplineConfig = field(default_factory=DisciplineConfig)
