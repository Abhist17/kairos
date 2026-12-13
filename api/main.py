"""
Kairos Engine — API with WebSocket streaming
"""

from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError, model_validator
import numpy as np

from engine.pipeline.market_pipeline import MarketPipeline
from engine.options.oi_gravity import OIGravityTracker
from engine.options.gamma_map import GammaGravityMap
from data.models.market_state import MarketState

app = FastAPI(title="Kairos Engine", version="0.3.0")

# Only for /health. Each request / stream gets its own pipeline: the regime
# classifier keeps state (regime age), which must not leak between clients.
MIN_CANDLES = MarketPipeline().min_candles
oi_tracker = OIGravityTracker()
gamma_map = GammaGravityMap()


class CandleInput(BaseModel):
    closes: list[float]
    highs: list[float]
    lows: list[float]
    opens: list[float]
    volumes: list[float]
    iv_series: list[float] | None = None
    symbol: str = "NIFTY"
    timestamp: datetime | None = None  # time of the LAST candle; default = now
    bar_minutes: float = 1.0
    dte_minutes: float | None = None  # default: from the NSE expiry calendar

    @model_validator(mode="after")
    def _check(self):
        cols = (self.closes, self.highs, self.lows, self.opens, self.volumes)
        n = len(self.closes)
        if any(len(col) != n for col in cols):
            raise ValueError("closes/highs/lows/opens/volumes must have equal length")
        if n < MIN_CANDLES:
            raise ValueError(f"need at least {MIN_CANDLES} candles, got {n}")
        if not np.all(np.isfinite(np.array(cols))) or min(self.closes) <= 0:
            raise ValueError("prices must be finite and positive")
        if self.bar_minutes <= 0:
            raise ValueError("bar_minutes must be > 0")
        return self


def _run(data: CandleInput, pipe: MarketPipeline) -> MarketState:
    arrays = [
        np.array(x, dtype=np.float64)
        for x in (data.closes, data.highs, data.lows, data.opens, data.volumes)
    ]
    iv = np.array(data.iv_series, dtype=np.float64) if data.iv_series else None
    return pipe.process(
        *arrays,
        iv,
        symbol=data.symbol,
        timestamp=data.timestamp,
        dte_minutes=data.dte_minutes,
    )


@app.post("/analyze", response_model=MarketState)
def analyze(data: CandleInput):
    return _run(data, MarketPipeline(bar_minutes=data.bar_minutes))


@app.post("/oi-gravity")
def oi_gravity(spot: float = 25000.0):
    result = oi_tracker.analyze(spot)
    return {
        "call_gravity": result.call_gravity,
        "put_gravity": result.put_gravity,
        "combined_gravity": result.combined_gravity,
        "max_pain": result.max_pain,
        "pcr": result.pcr_overall,
        "velocity": result.gravity_velocity,
        "synthetic": result.synthetic,  # True: no chain supplied, illustrative only
    }


@app.post("/gamma-map")
def gamma_exposure(spot: float = 25000.0, iv: float = 0.15):
    result = gamma_map.estimate(spot, iv=iv)
    return {
        "total_gex": result.total_gamma_exposure,
        "flip_strike": result.gamma_flip_strike,
        "max_gamma_strike": result.max_gamma_strike,
        "regime": result.regime_note,
    }


@app.get("/health")
def health():
    return {"status": "ok", "version": "0.3.0", "min_candles": MIN_CANDLES}


@app.websocket("/ws/stream")
async def stream(ws: WebSocket):
    """
    WebSocket streaming: client sends a CandleInput JSON per update,
    server responds with the full MarketState (or {"error": ...}).
    """
    await ws.accept()
    pipe = None  # one pipeline per connection: regime age is per stream
    try:
        while True:
            raw = await ws.receive_text()
            try:
                data = CandleInput.model_validate_json(raw)
            except ValidationError as e:
                await ws.send_json(
                    {"error": e.errors(include_url=False, include_context=False)}
                )
                continue
            pipe = pipe or MarketPipeline(bar_minutes=data.bar_minutes)
            await ws.send_text(_run(data, pipe).model_dump_json())
    except WebSocketDisconnect:
        pass
