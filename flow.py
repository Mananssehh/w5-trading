"""Live order flow and index futures: information that is not in the charts.

ORDER FLOW (from Alpaca, no extra account needed)
  Every trade in SPY / QQQ over the last few minutes is marked as a buy (it
  printed higher than the trade before) or a sell (lower). The balance, from
  -1 (all selling) to +1 (all buying), is the flow. The latest quote adds
  which side has more size waiting (bid vs ask).
  On Alpaca's free plan this is IEX only, a few percent of all trading, so
  it is a sample of the flow. Set data_feed = "sip" in config.py if you have
  the paid plan: then it is every trade.

FUTURES (ES = S&P 500, NQ = Nasdaq 100)
  Alpaca has no index-futures data. futures_source in config.py chooses
  where it comes from:
    "yahoo"  free, no account, but about 10 minutes delayed. Good for the
             overnight move and the day's direction; too slow to lead SPY.
    "none"   off.
  A real-time futures feed needs a paid data provider or a futures broker;
  add it in futures_bars() below (it only has to return 1-minute closes).

Nothing here has history to test on. The readings are saved with every alert
and trade (journal), can veto a trade that goes hard against them, and after
a few weeks of paper trading can be judged with report.py / analyze.py.
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

from config import Config

log = logging.getLogger("bot")
FUTURES = {"SPY": "ES=F", "SPX": "ES=F", "XSP": "ES=F", "QQQ": "NQ=F"}
_warned = set()


def order_flow(trades: pd.DataFrame, now: pd.Timestamp, cfg: Config) -> dict:
    """trades: one symbol's recent trades (index = time, columns price, size)."""
    out = {"flow_1m": None, "flow_5m": None, "flow_15m": None, "flow_trades_5m": 0, "flow_big_5m": None}
    if trades is None or len(trades) < 5:
        return out
    t = trades.sort_index()
    if "side" in t:                                  # the source already knows: bought at the ask (+1) or sold at the bid (-1)
        step = t["side"]
    else:
        step = np.sign(t["price"].diff()).replace(0, np.nan).ffill().fillna(0.0)  # tick rule: unchanged price keeps the last side
    signed = step * t["size"]
    for label, minutes in (("1m", 1), ("5m", 5), ("15m", 15)):
        w = t.index >= now - pd.Timedelta(minutes=minutes)
        vol = float(t["size"][w].sum())
        if w.sum() >= cfg.flow_min_trades and vol > 0:
            out[f"flow_{label}"] = round(float(signed[w].sum()) / vol, 3)
    w5 = t.index >= now - pd.Timedelta(minutes=5)
    out["flow_trades_5m"] = int(w5.sum())
    if w5.sum() >= cfg.flow_min_trades:                                           # flow of the biggest trades only
        big = w5 & (t["size"] >= t["size"][w5].quantile(0.9))
        if t["size"][big].sum() > 0:
            out["flow_big_5m"] = round(float(signed[big].sum() / t["size"][big].sum()), 3)
    return out


def quote_balance(bid_size: float, ask_size: float) -> Optional[float]:
    """+1 = all the waiting size is on the bid (buyers), -1 = all on the ask."""
    tot = (bid_size or 0) + (ask_size or 0)
    return round(((bid_size or 0) - (ask_size or 0)) / tot, 3) if tot > 0 else None


def futures_bars(symbol: str, cfg: Config) -> Optional[pd.DataFrame]:
    """Recent 1-minute closes of the future behind `symbol`, or None."""
    fut = FUTURES.get(symbol)
    if cfg.futures_source == "none" or fut is None:
        return None
    if cfg.futures_source == "yahoo":
        try:
            import yfinance as yf
            df = yf.Ticker(fut).history(period="2d", interval="1m", prepost=True)
            if df is None or df.empty:
                return None
            df.index = df.index.tz_convert("America/New_York").tz_localize(None)
            return df.rename(columns=str.lower)[["close"]]
        except Exception as e:
            if "yahoo" not in _warned:
                _warned.add("yahoo")
                log.warning("futures data unavailable (%s). Install it with: pip install yfinance", e)
            return None
    return None


def futures_context(symbol: str, now: pd.Timestamp, cfg: Config, bars: Optional[pd.DataFrame] = None) -> dict:
    """`bars`: live 1-minute futures closes if a real-time source is connected."""
    out = {"fut_15m": None, "fut_overnight_pct": None, "fut_age_min": None}
    if bars is None:
        bars = futures_bars(symbol, cfg)
    if bars is None or len(bars) < 20:
        return out
    c = bars["close"]
    out["fut_age_min"] = round(max((now - c.index[-1]).total_seconds() / 60, 0.0), 1)     # how stale the last futures price is
    r = np.log(c).diff().dropna()
    typical = r.tail(240).std() * np.sqrt(15)
    if typical > 0 and len(c) > 16:
        out["fut_15m"] = round(float(np.log(c.iloc[-1] / c.iloc[-16]) / typical), 3)     # last 15-min move in typical moves
    prev = c[c.index < now.normalize() - pd.Timedelta(hours=8)]                           # yesterday's 4pm area
    today_open = c[(c.index >= now.normalize()) & (c.index <= now.normalize() + pd.Timedelta(hours=9, minutes=30))]
    if len(prev) and len(today_open):
        out["fut_overnight_pct"] = round(100 * float(today_open.iloc[-1] / prev.iloc[-1] - 1), 3)
    return out


def flow_veto(direction: int, f: dict, cfg: Config) -> Optional[str]:
    """Reason to skip a trade because order flow or futures are hard against it."""
    if not cfg.flow_filter or not f:
        return None
    v = f.get("flow_5m")
    if v is not None and f.get("flow_trades_5m", 0) >= cfg.flow_veto_min_trades and v * direction <= -cfg.flow_block_level:
        return f"order flow against it ({v:+.2f} over 5 min)"
    z, age = f.get("fut_15m"), f.get("fut_age_min")
    if z is not None and age is not None and age <= cfg.futures_max_age_min and z * direction <= -cfg.context_block_level:
        return f"futures moving the other way ({z:+.1f})"
    return None
