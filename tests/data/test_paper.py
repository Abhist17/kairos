"""Paper agent: one buy near the close, one sell next morning, never on stale prices."""

from datetime import date, datetime

import pytest

import paper
from data.storage import trade_tracker
from data.storage.trade_tracker import TradeTracker

EXP = date(2026, 12, 29)


class FakeNSE:
    def __init__(self, now, quotes, last):
        self.now, self.quotes, self.last = now, quotes, last

    def get_day_range(self):
        return 25800, 25600, self.last, 25700

    def get_expiries(self):
        return [date(2026, 12, 22), EXP, date(2027, 1, 5)]

    def get_option_quotes(self, expiry):
        assert expiry == EXP
        return self.now, self.quotes


@pytest.fixture
def at(tmp_path, monkeypatch):
    book = TradeTracker(str(tmp_path / "p.db"))

    def go(now, quotes, stamp=None, last=25745):  # 72% of the range -> call
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return now

        monkeypatch.setattr(trade_tracker, "datetime", Clock)
        return paper.step(book, FakeNSE(stamp or now, quotes, last), now)

    go.book = book
    return go


CHAIN = {(26000.0, "CE"): (110, 111, 9000), (26050.0, "CE"): (92, 93, 9000), (26100.0, "CE"): (98, 99, 20)}


def test_buys_once_then_sells_next_open(at):
    fri, mon = datetime(2026, 12, 18, 15, 20), datetime(2026, 12, 21, 9, 16)
    assert "26050 CE" in at(fri, CHAIN)[0]  # 26000 is over Rs 110, 26100 hardly trades
    assert at(fri.replace(minute=21), CHAIN) == []  # no second buy, no same-day sale
    assert "SOLD" in at(mon, {(26050.0, "CE"): (120, 121, 10)})[0]
    assert at(mon.replace(minute=17), CHAIN) == []
    pnl = (120 - 93) * 130 - paper.COST.round_trip(93, 120, 130)  # ask in, bid out, charges
    assert paper.profit(at.book) == pytest.approx(pnl)


def test_stale_prices_or_no_buyer_do_nothing(at):
    fri, mon = datetime(2026, 12, 18, 15, 20), datetime(2026, 12, 21, 9, 16)
    with pytest.raises(paper.NotNow):
        at(mon.replace(hour=15, minute=20), CHAIN, stamp=fri)
    at(fri, CHAIN)
    with pytest.raises(paper.NotNow):
        at(mon, {(26050.0, "CE"): (0, 121, 10)})
    assert len(at.book.get_open_trades()) == 1


def test_missed_morning_sells_late_then_buys(at):
    at(datetime(2026, 12, 18, 15, 20), CHAIN)
    out = at(datetime(2026, 12, 21, 15, 20), CHAIN)
    assert "SOLD" in out[0] and "BOUGHT" in out[1]
    assert paper.closed_trades(at.book)[0]["exit_reason"] == "late"


def test_no_trade_mid_range(at):
    with pytest.raises(paper.NotNow, match="middle"):
        at(datetime(2026, 12, 18, 15, 20), CHAIN, last=25700)


def test_outside_hours(at):
    assert at(datetime(2026, 12, 18, 12, 0), CHAIN) == [] and at(datetime(2026, 12, 18, 16, 0), CHAIN) == []
