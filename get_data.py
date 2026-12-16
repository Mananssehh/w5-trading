"""Downloads free 1-minute S&P 500 and Nasdaq 100 history and converts it
into the CSV format backtest.py reads (data/<SYMBOL>_<year>.csv).

Sources (public GitHub repositories):
  * FutureSharks/financial-data (GPL-3.0): Oanda SPX500_USD and NAS100_USD,
    1-minute bars, 2005 to May 2020, UTC. These are index CFD prices; the
    "volume" column is the number of price updates, not shares traded.
  * TheSnowGuru/Financial-Time-Series-Data-Features (MIT): S&P 500 and
    Nasdaq 100 index CFD, 1-minute, Feb-Sep 2023, GMT, no usable volume.

Index levels are divided so prices look like the ETFs the bot trades
(S&P 500 / 10 ~ SPY, Nasdaq 100 / 41 ~ QQQ). Only the regular session
(09:30-16:00 New York) is kept.

    python get_data.py                 # 2010-2020 plus 2023
    python get_data.py 2018 2020       # just those years
"""
import io
import os
import sys
import urllib.request

import pandas as pd

OANDA = ("https://raw.githubusercontent.com/FutureSharks/financial-data/HEAD/"
         "pyfinancialdata/data/currencies/oanda/{inst}/{y}/oanda-{inst}-{y}-{m}.csv")
SNOW = "https://raw.githubusercontent.com/TheSnowGuru/Financial-Time-Series-Data-Features/HEAD/indices/{path}"
SYMBOLS = {"SPY": ("SPX500_USD", 10.0, "s%26p500/USA500IDXUSD_M1.csv"),
           "QQQ": ("NAS100_USD", 41.0, "nasdaq100/USATECHIDXUSD_M1.csv")}
COLS = ["open", "high", "low", "close", "volume"]


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def to_session(df: pd.DataFrame, divisor: float) -> pd.DataFrame:
    """UTC index -> New York regular session, ETF-like prices."""
    df = df[~df.index.duplicated()].sort_index()
    df.index = df.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    df = df.between_time("09:30", "15:59")
    df = df[df.index.dayofweek < 5].copy()
    df[["open", "high", "low", "close"]] = (df[["open", "high", "low", "close"]] / divisor).round(3)
    full = df.groupby(df.index.normalize())["close"].transform("size") >= 300   # drop holidays / broken days
    return df[full][COLS]


def oanda_year(symbol: str, year: int) -> pd.DataFrame:
    inst, div, _ = SYMBOLS[symbol]
    parts = []
    for m in range(1, 13):
        try:
            raw = _get(OANDA.format(inst=inst, y=year, m=m))
        except Exception:
            continue
        parts.append(pd.read_csv(io.BytesIO(raw), parse_dates=["time"], index_col="time"))
    return to_session(pd.concat(parts), div) if parts else pd.DataFrame()


def snow_2023(symbol: str) -> pd.DataFrame:
    _, div, path = SYMBOLS[symbol]
    df = pd.read_csv(io.BytesIO(_get(SNOW.format(path=path))), sep="\t", parse_dates=["Time"], index_col="Time")
    df.columns = [c.lower() for c in df.columns]
    return to_session(df, div)


if __name__ == "__main__":
    lo, hi = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (2010, 2023)
    os.makedirs("data", exist_ok=True)
    for sym in SYMBOLS:
        for year in range(lo, hi + 1):
            if 2021 <= year <= 2022:
                continue
            df = snow_2023(sym) if year == 2023 else oanda_year(sym, year)
            if df.empty:
                continue
            df.index.name = "timestamp"
            df.to_csv(f"data/{sym}_{year}.csv")
            print(f"{sym} {year}: {df.index.normalize().nunique()} days, {len(df):,} bars, "
                  f"{df.close.iloc[0]:.2f} -> {df.close.iloc[-1]:.2f}")
