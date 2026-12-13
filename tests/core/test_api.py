"""API input validation at the trust boundary."""

import numpy as np
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def _payload(n=150):
    c = (25000 + np.cumsum(np.random.default_rng(0).normal(0, 3, n))).tolist()
    return {"closes": c, "highs": [x + 2 for x in c], "lows": [x - 2 for x in c],
            "opens": c, "volumes": [0.0] * n, "timestamp": "2026-12-14T11:00:00"}


def test_analyze_ok():
    r = client.post("/analyze", json=_payload())
    assert r.status_code == 200 and r.json()["last_price"] > 0


def test_rejects_mismatched_lengths():
    p = _payload()
    p["highs"] = p["highs"][:-1]
    assert client.post("/analyze", json=p).status_code == 422


def test_rejects_too_few_candles():
    assert client.post("/analyze", json=_payload(50)).status_code == 422
