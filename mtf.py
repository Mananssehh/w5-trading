"""Higher-timeframe confirmation.

The base (e.g. 1-minute) bars are resampled into each timeframe in
cfg.confirm_timeframes. Every timeframe runs the full signal engine, and the
results are blended into one HTFContext that entries must agree with and
exits watch for reversals. Only completed higher-TF bars are used.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import adaptive
from config import Config
from signals import Snapshot, add_indicators, cluster_levels, composite, evaluate, find_pivots

AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


DAILY = 390          # minutes in a session: timeframe 390 means daily candles


def tf_label(tf: int) -> str:
    return "daily" if tf >= DAILY else f"{tf}m"


def resample(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Session-aligned bars (09:30, 09:45, ...); 390 gives one candle per day."""
    if minutes >= DAILY:
        out = df.groupby(df.index.normalize()).agg(AGG)
        out.index = out.index + pd.Timedelta(hours=9, minutes=30)
        return out.dropna(subset=["open"])
    out = df.resample(f"{minutes}min", origin="start_day", offset="9h30min",
                      label="left", closed="left").agg(AGG)
    return out.dropna(subset=["open"])


@dataclass
class HTFContext:
    scores: Dict[int, float]
    score: float
    bear: List[str]
    bull: List[str]
    snaps: Dict[int, Snapshot] = field(default_factory=dict)

    def against(self, direction: int) -> List[str]:
        return self.bear if direction == 1 else self.bull

    def describe(self) -> str:
        return "htf " + " ".join(f"{tf_label(tf)}={s:+.2f}" for tf, s in self.scores.items()) + f" blend={self.score:+.2f}"


def combine(snaps: Dict[int, Snapshot], cfg: Config) -> HTFContext:
    hw = adaptive.htf_weights(cfg)
    w = {tf: hw.get(tf, 1.0) for tf in snaps}
    score = sum(w[tf] * s.score for tf, s in snaps.items()) / sum(w.values())
    bear = [f"{tf_label(tf)} {c}" for tf, s in snaps.items() for c in s.bearish_reversal]
    bull = [f"{tf_label(tf)} {c}" for tf, s in snaps.items() for c in s.bullish_reversal]
    return HTFContext({tf: s.score for tf, s in snaps.items()}, float(score), bear, bull, snaps)


def _min_bars(tf: int, cfg: Config) -> int:
    return cfg.daily_min_bars if tf >= DAILY else cfg.htf_min_bars


def live_context(base: pd.DataFrame, cfg: Config, daily: pd.DataFrame = None) -> Optional[HTFContext]:
    """Context from raw base bars (live bot). `daily` = completed daily
    candles (indexed at 09:30 of each day) for the daily timeframe."""
    last_close = base.index[-1] + pd.Timedelta(minutes=cfg.bar_minutes)
    snaps = {}
    for tf in cfg.confirm_timeframes:
        r = daily if (tf >= DAILY and daily is not None) else resample(base, tf)
        r = r[r.index + pd.Timedelta(minutes=tf) <= last_close]   # completed bars only
        if len(r) < _min_bars(tf, cfg):
            return None
        snaps[tf] = evaluate(add_indicators(r, cfg), cfg, tf)
    return combine(snaps, cfg)


class LevelBook:
    """15-minute ATR and support/resistance levels as known at a given time.
    Used to plan each trade's target and stop."""

    def __init__(self, base: pd.DataFrame, cfg: Config, minutes: int = 15):
        self.cfg, self.minutes = cfg, minutes
        self.df = add_indicators(resample(base, minutes), cfg)
        self.ends = (self.df.index + pd.Timedelta(minutes=minutes)).values

    def at(self, t: pd.Timestamp):
        """(atr, sorted levels) from completed bars only, or (None, [])."""
        j = int(np.searchsorted(self.ends, np.datetime64(t), side="right")) - 1
        if j < 30:
            return None, []
        w = self.df.iloc[max(0, j - self.cfg.lookback_bars + 1): j + 1]
        atr = float(w["atr"].values[-1])
        highs, lows = find_pivots(w["high"].values, w["low"].values, self.cfg.pivot_left, self.cfg.pivot_right)
        return atr, sorted(p for p, _ in cluster_levels(highs + lows, 0.5 * atr))


class HTFTimeline:
    """Precomputed contexts for the backtester; .at(t) returns what was
    knowable at time t."""

    def __init__(self, base: pd.DataFrame, cfg: Config, daily: pd.DataFrame = None):
        """`daily`: daily candles reaching further back than `base` (optional)."""
        self.cfg, self.tfs = cfg, {}
        for tf in cfg.confirm_timeframes:
            r = add_indicators(daily if (tf >= DAILY and daily is not None) else resample(base, tf), cfg)
            ends = (r.index + pd.Timedelta(minutes=tf)).values
            need = _min_bars(tf, cfg)
            first = base.index[0] - pd.Timedelta(days=1)          # no need to score bars before the data starts
            snaps = [evaluate(r.iloc[: j + 1], cfg, tf) if (j + 1 >= need and r.index[j] >= first) else None
                     for j in range(len(r))]
            self.tfs[tf] = (ends, snaps)

    def at(self, t: pd.Timestamp) -> Optional[HTFContext]:
        snaps = {}
        for tf, (ends, lst) in self.tfs.items():
            j = int(np.searchsorted(ends, np.datetime64(t), side="right")) - 1
            if j < 0 or lst[j] is None:
                return None
            s = lst[j]
            s.score = composite(s.components, adaptive.component_weights(self.cfg, tf))  # current weights
            snaps[tf] = s
        return combine(snaps, self.cfg)
