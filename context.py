"""Market context the price charts of SPY and QQQ don't show.

1. Scheduled events (events.csv): Fed decisions, CPI inflation, jobs reports.
   No new trades just before and after a release during market hours; after a
   pre-market release (08:30) the first minutes of the session are skipped.
   The file is plain text: add or correct dates as agencies publish them.
2. Leading stocks: the largest index members often move first. Their combined
   15-minute move, in units of their own typical move.
3. Volatility gauge: VIXY (an ETF that tracks VIX futures) stands in for the
   VIX, which Alpaca's data feed does not carry. A jump means fear is rising.

Leaders and the gauge can veto a trade that goes against them, and all
readings are saved with each trade so their value can be measured later.
None of this has been tested on history.
"""
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from config import Config

EVENTS_FILE = "events.csv"
_events = None


def load_events(path: str = EVENTS_FILE) -> pd.DataFrame:
    global _events
    if _events is None:
        if os.path.exists(path):
            e = pd.read_csv(path)
            e["when"] = pd.to_datetime(e["date"] + " " + e["time"])
            _events = e
        else:
            _events = pd.DataFrame(columns=["date", "time", "event", "when"])
    return _events


def event_block(now: pd.Timestamp, cfg: Config) -> Tuple[Optional[str], bool]:
    """(reason not to open a trade right now or None, is today an event day)."""
    e = load_events()
    today = e[e["when"].dt.normalize() == now.normalize()] if len(e) else e
    if not cfg.event_filter or not len(today):
        return None, bool(len(today))
    open_ = now.normalize() + pd.Timedelta(hours=9, minutes=30)
    for _, r in today.iterrows():
        if r["when"] < open_:                                    # released before the open
            if now < open_ + pd.Timedelta(minutes=cfg.event_open_skip_minutes):
                return f"{r['event']} released this morning; waiting {cfg.event_open_skip_minutes} min after the open", True
        elif r["when"] - pd.Timedelta(minutes=cfg.event_block_before) <= now <= r["when"] + pd.Timedelta(minutes=cfg.event_block_after):
            return f"{r['event']} at {r['time']}", True
    return None, True


def _z15(close: pd.Series) -> float:
    """Last 15-minute move divided by a typical 15-minute move."""
    r = np.log(close).diff().dropna()
    if len(r) < 30 or len(close) < 16:
        return float("nan")
    typical = r.std() * np.sqrt(15)
    return float(np.log(close.iloc[-1] / close.iloc[-16]) / typical) if typical > 0 else float("nan")


def market_context(bars_by_symbol: dict, cfg: Config) -> dict:
    """bars_by_symbol: {symbol: recent 1-minute bars}. Returns the readings."""
    zs = [_z15(bars_by_symbol[s]["close"]) for s in cfg.leader_symbols if s in bars_by_symbol and len(bars_by_symbol[s])]
    zs = [z for z in zs if z == z]
    out = {"ctx_leaders": round(float(np.mean(zs)), 3) if zs else None,
           "ctx_breadth": round(float(np.mean([z > 0 for z in zs])), 2) if zs else None, "ctx_vix": None}
    v = bars_by_symbol.get(cfg.vix_proxy)
    if v is not None and len(v):
        z = _z15(v["close"])
        out["ctx_vix"] = round(z, 3) if z == z else None
    return out


def context_veto(direction: int, ctx: dict, cfg: Config) -> Optional[str]:
    """Reason to skip a trade because leaders or the volatility gauge are moving hard against it."""
    if not cfg.context_filter or not ctx:
        return None
    lead, vix = ctx.get("ctx_leaders"), ctx.get("ctx_vix")
    if lead is not None and lead * direction <= -cfg.context_block_level:
        return f"leading stocks moving the other way ({lead:+.1f})"
    if vix is not None and vix * direction >= cfg.context_block_level:      # rising volatility is bad for calls
        return f"volatility gauge moving against it ({vix:+.1f})"
    return None
