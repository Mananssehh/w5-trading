"""Statistical ("quant") inputs for the entry model, computed from price alone.

They describe things chart signals don't: how stretched price is in
standard-deviation terms, how it has moved over several short horizons,
where it sits in today's range and the opening range, the overnight gap,
whether volatility is unusually high, and whether this symbol is running
ahead of or behind its partner (SPY against QQQ).

Everything uses only bars that have already closed.
"""
import numpy as np
import pandas as pd

from config import Config

Q_FEATURES = ["q_ret5", "q_ret15", "q_ret30", "q_ret60", "q_z60", "q_z240", "q_from_open", "q_day_pos", "q_gap",
              "q_or_pos", "q_volreg", "q_rel15", "q_rel60"]


def add_quant(df: pd.DataFrame, cfg: Config, pair: pd.DataFrame = None) -> pd.DataFrame:
    """df: 1-minute frame from signals.add_indicators. pair: the partner
    symbol's bars (same timestamps), or None."""
    df = df.copy()
    c, atr = df["close"], df["atr"].replace(0, np.nan)
    day = df.index.normalize()
    minute = df.index.hour * 60 + df.index.minute - 570
    day_atr = atr.rolling(390, min_periods=60).mean() * np.sqrt(390)         # a typical full-day move

    for n in (5, 15, 30, 60):                                                # recent moves, in typical-move units
        df[f"q_ret{n}"] = (c - c.shift(n)) / (atr * np.sqrt(n))
    for n in (60, 240):                                                      # how stretched: standard deviations from the mean
        df[f"q_z{n}"] = (c - c.rolling(n).mean()) / c.rolling(n).std().replace(0, np.nan)

    g = df.groupby(day)
    day_open = g["open"].transform("first")
    hi, lo = g["high"].cummax(), g["low"].cummin()
    df["q_from_open"] = (c - day_open) / day_atr                             # today's move so far
    df["q_day_pos"] = ((c - lo) / (hi - lo).replace(0, np.nan)).fillna(0.5)  # 0 = at the day's low, 1 = at its high
    last_close = g["close"].last()
    prev_close = pd.Series(day.map(last_close.shift(1)), index=df.index)
    df["q_gap"] = (day_open - prev_close) / day_atr                          # overnight gap

    first30 = minute < 30                                                    # opening range: first 30 minutes
    or_hi = df["high"].where(first30).groupby(day).cummax().groupby(day).ffill()
    or_lo = df["low"].where(first30).groupby(day).cummin().groupby(day).ffill()
    pos = (c - (or_hi + or_lo) / 2) / (or_hi - or_lo).replace(0, np.nan)
    df["q_or_pos"] = pos.where(~first30, 0.0)                                # above +0.5 = broke out upward

    df["q_volreg"] = atr / atr.rolling(390 * 10, min_periods=390).mean()     # volatility now vs the last 10 days

    if pair is not None and len(pair):
        pc = pair["close"].reindex(df.index).ffill()
        for n in (15, 60):                                                   # this symbol's move minus its partner's
            rel = np.log(c / c.shift(n)) - np.log(pc / pc.shift(n))
            df[f"q_rel{n}"] = rel / (atr / c * np.sqrt(n))
    else:
        df["q_rel15"] = df["q_rel60"] = np.nan
    df[Q_FEATURES] = df[Q_FEATURES].replace([np.inf, -np.inf], np.nan).clip(-10, 10)
    return df
