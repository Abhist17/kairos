"""
Kairos — real NIFTY option prices from NSE's daily F&O bhavcopy (free, public).

One row per strike per day: the option's real traded open/high/low/close/last.
`close` is NSE's official close = average of the last 30 minutes, NOT a price you
can trade at; `last` is the final trade (only in files since July 2024, else NULL).
Stored in data/storage/nifty_options.db (gitignored). Re-running only fetches
days that are missing.

Usage: python -m data.collectors.nse_bhavcopy --start 2022-01-01
"""

import argparse
import io
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import requests

DB = "data/storage/nifty_options.db"
BASE = "https://nsearchives.nseindia.com/content"
UDIFF_START = date(2024, 7, 8)  # NSE switched file formats here
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/120 Safari/537.36"}
COLS = ["day", "expiry", "strike", "opt", "open", "high", "low", "close", "last", "contracts", "oi"]


def parse(raw: bytes, day: date) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), compression="zip", low_memory=False)
    if day >= UDIFF_START:
        df = df[(df.TckrSymb == "NIFTY") & (df.FinInstrmTp == "IDO")]
        df = df[["XpryDt", "StrkPric", "OptnTp", "OpnPric", "HghPric", "LwPric",
                 "ClsPric", "LastPric", "TtlTradgVol", "OpnIntrst"]]
    else:
        df = df[(df.SYMBOL == "NIFTY") & (df.INSTRUMENT == "OPTIDX")]
        df = df.assign(LAST=None)[["EXPIRY_DT", "STRIKE_PR", "OPTION_TYP", "OPEN", "HIGH",
                                   "LOW", "CLOSE", "LAST", "CONTRACTS", "OPEN_INT"]]
    df.columns = COLS[1:]
    df = df[df.contracts > 0].copy()  # untraded strikes carry no real price
    df["expiry"] = pd.to_datetime(df.expiry, format="%Y-%m-%d" if day >= UDIFF_START else "%d-%b-%Y").dt.strftime("%Y-%m-%d")
    df.insert(0, "day", day.isoformat())
    return df


def fetch(day: date):
    """DataFrame, None on 404 (holiday). Raises after 4 failed tries, so a network
    error is never mistaken for a holiday."""
    if day >= UDIFF_START:
        url = f"{BASE}/fo/BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
    else:
        mon = f"{day:%b}".upper()
        url = f"{BASE}/historical/DERIVATIVES/{day.year}/{mon}/fo{day:%d}{mon}{day.year}bhav.csv.zip"
    err = None
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return parse(r.content, day)
        except Exception as e:
            err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{day}: {err}")


def fetch_spot(day: date):
    """NIFTY (open, high, low, close) from NSE's index file; None if not published."""
    r = requests.get(f"{BASE}/indices/ind_close_all_{day:%d%m%Y}.csv", headers=HEADERS, timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text)).set_index("Index Name")
    cols = ["Open Index Value", "High Index Value", "Low Index Value", "Closing Index Value"]
    return tuple(float(x) for x in df.loc["Nifty 50", cols])


def update(start: date, end: date, db: str = DB) -> None:
    con = sqlite3.connect(db)
    con.execute(f"CREATE TABLE IF NOT EXISTS opt ({', '.join(COLS)}, PRIMARY KEY (day, expiry, strike, opt))")
    have = {r[0] for r in con.execute("SELECT DISTINCT day FROM opt")}
    days = [start + timedelta(n) for n in range((end - start).days + 1)]
    days = [d for d in days if d.isoformat() not in have]  # weekends too: NSE holds special sessions
    failed, saved = [], 0

    def safe(d):
        try:
            return d, fetch(d), None
        except Exception as e:
            return d, None, str(e)

    with ThreadPoolExecutor(4) as pool:
        for d, df, err in pool.map(safe, days):
            if err:
                failed.append(err)
            elif df is not None and len(df):
                df.to_sql("opt", con, if_exists="append", index=False)
                con.commit()
                saved += 1
    con.close()
    print(f"saved {saved} days, {len(days) - saved - len(failed)} holidays, {len(failed)} FAILED")
    for f in failed[:10]:
        print("  ", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, default=date(2022, 1, 1))
    ap.add_argument("--end", type=date.fromisoformat, default=date.today())
    a = ap.parse_args()
    update(a.start, a.end)
