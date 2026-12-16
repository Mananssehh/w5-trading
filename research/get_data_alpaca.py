"""Downloads real 1-minute SPY and QQQ bars from Alpaca (2016 to today) into
data/<SYMBOL>_<year>.csv, the same format get_data.py writes and backtest.py reads.

Uses the Alpaca keys you already saved in the app (keys.json) or set in your
environment. Read-only: it only requests price history, it places no orders.
Alpaca's free plan includes full-market (SIP) history from 2016, except the
last 15 minutes.

    python get_data_alpaca.py              # 2016 to today, SPY and QQQ
    python get_data_alpaca.py 2021 2026    # just those years

Replaces any data/SPY_<year>.csv / QQQ_<year>.csv already there (the older
files from get_data.py are index CFD prices; these are the real ETFs).
Takes about 5-15 minutes.
"""
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

import keys

SYMBOLS = ("SPY", "QQQ")
COLS = ["open", "high", "low", "close", "volume"]


def client() -> StockHistoricalDataClient:
    keys.load()
    k, s = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
    if not k or not s:
        sys.exit("No Alpaca keys found. Enter your paper keys in the app's Keys page (or set APCA_API_KEY_ID / "
                 "APCA_API_SECRET_KEY) and run this again.")
    return StockHistoricalDataClient(k, s)


def month_bars(cl, sym: str, start: datetime, end: datetime) -> pd.DataFrame:
    req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame.Minute, start=start, end=end,
                           feed=DataFeed.SIP, adjustment=Adjustment.RAW)
    df = cl.get_stock_bars(req).df
    if df.empty:
        return df
    df = df.xs(sym, level="symbol") if isinstance(df.index, pd.MultiIndex) else df
    return df[COLS]


def to_session(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df.index.duplicated()].sort_index()
    df.index = df.index.tz_convert("America/New_York").tz_localize(None)
    df = df.between_time("09:30", "15:59")
    full = df.groupby(df.index.normalize())["close"].transform("size") >= 300   # drop half days / broken days
    return df[full]


if __name__ == "__main__":
    lo, hi = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (2016, datetime.now().year)
    cl = client()
    os.makedirs("data", exist_ok=True)
    stop = datetime.now(timezone.utc) - timedelta(minutes=20)
    for sym in SYMBOLS:
        for year in range(lo, hi + 1):
            parts = []
            for m in range(1, 13):
                start = datetime(year, m, 1, tzinfo=timezone.utc)
                if start >= stop:
                    break
                end = min(datetime(year + (m == 12), m % 12 + 1, 1, tzinfo=timezone.utc), stop)
                try:
                    parts.append(month_bars(cl, sym, start, end))
                except Exception as e:                  # noqa: BLE001 - report and keep going
                    print(f"  {sym} {year}-{m:02d}: {e}")
            parts = [p for p in parts if len(p)]
            if not parts:
                print(f"{sym} {year}: no data")
                continue
            df = to_session(pd.concat(parts))
            df.index.name = "timestamp"
            df.to_csv(f"data/{sym}_{year}.csv")
            print(f"{sym} {year}: {df.index.normalize().nunique()} days, {len(df):,} bars, "
                  f"{df.close.iloc[0]:.2f} -> {df.close.iloc[-1]:.2f}", flush=True)
    print("\nDone. Tell Claude the download finished.")
