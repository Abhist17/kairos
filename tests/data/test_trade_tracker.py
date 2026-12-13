"""Journal P&L is points x quantity, and old DBs migrate in place."""

import sqlite3

from data.storage.trade_tracker import TradeTracker


def test_rupee_pnl_uses_quantity(tmp_path):
    t = TradeTracker(str(tmp_path / "t.db"))
    a = t.log_entry("NIFTY", 24500, "CE", 100.0, 80.0, 140.0)  # default 1 lot = 65
    b = t.log_entry("NIFTY", 24500, "PE", 100.0, 80.0, 140.0, quantity=130)
    t.log_exit(a, 110.0)
    t.log_exit(b, 90.0)
    s = t.get_stats()
    assert s["total_pnl"] == 10 * 65 - 10 * 130 and s["wins"] == 1


def test_migrates_db_without_quantity(tmp_path):
    db = str(tmp_path / "old.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, timestamp TEXT, symbol TEXT,"
                " entry_price REAL, pnl REAL, status TEXT, created_at TEXT)")
    con.execute("INSERT INTO trades VALUES (1,'x','NIFTY',100,5,'CLOSED','x')")
    con.commit()
    con.close()
    assert TradeTracker(db).get_stats()["total_pnl"] == 5 * 65  # old row kept, = 1 lot
