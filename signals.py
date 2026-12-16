"""Signal engine.

Every signal returns a score between -1 (bearish) and +1 (bullish). The
composite is their weighted average. Reversal evidence is tracked separately
so open positions can be sold on early warning signs, before the composite
has fully flipped.

Nothing here looks ahead: indicators are causal, and swing points only count
once `pivot_right` bars have closed after them.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import adaptive
from config import Config

Pivot = Tuple[int, float]


# --------------------------------------------------------------------------
# Indicators
# --------------------------------------------------------------------------
def is_intraday(df: pd.DataFrame) -> bool:
    if len(df) < 3:
        return False
    return df.index.to_series().diff().median() < pd.Timedelta(hours=20)


def add_indicators(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """df needs columns open, high, low, close, volume and a DatetimeIndex."""
    df = df.copy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

    ema_fast = c.ewm(span=cfg.macd_fast, adjust=False).mean()
    ema_slow = c.ewm(span=cfg.macd_slow, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=cfg.macd_signal, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    mid = c.rolling(cfg.bb_period).mean()
    sd = c.rolling(cfg.bb_period).std(ddof=0)
    df["bb_mid"] = mid
    df["bb_upper"] = mid + cfg.bb_std * sd
    df["bb_lower"] = mid - cfg.bb_std * sd
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / mid

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / cfg.atr_period, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    df["rsi"] = df["rsi"].fillna(50)

    df["ema_fast"] = ema_fast
    df["ema_slow"] = ema_slow
    df["ema_trend"] = c.ewm(span=cfg.trend_ema, adjust=False).mean()
    df["ma"] = c.rolling(cfg.ma_period).mean()
    df["vol_ma"] = v.rolling(20).mean()
    # momentum: how far price has travelled over the last few bars, in units of a typical move
    n = cfg.rsi_momentum_bars
    df["mom"] = ((c - c.shift(n)) / (df["atr"] * np.sqrt(n)).replace(0, np.nan)).fillna(0.0)
    df["hist_sd"] = df["macd_hist"].rolling(50, min_periods=20).std()

    # Relative volume: this bar's volume against the usual volume at the same
    # time of day (volume is naturally heavy at the open and close), then
    # whether that has been building or fading over the last few bars.
    if is_intraday(df):
        tod = df.index.hour * 60 + df.index.minute
        usual = v.groupby(tod).transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        rvol = (v / usual.replace(0, np.nan)).fillna(v / df["vol_ma"].replace(0, np.nan))
    else:
        rvol = v / df["vol_ma"].shift(1).replace(0, np.nan)
    rvol = rvol.replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0, 10)
    df["rvol"] = rvol
    df["vol_trend"] = (rvol.rolling(5).mean() / rvol.shift(5).rolling(15, min_periods=5).mean().replace(0, np.nan) - 1).fillna(0.0)

    # VWAP: anchored to each session intraday, rolling 20 bars on daily data
    tp = (h + l + c) / 3
    if is_intraday(df):
        day = df.index.normalize()
        df["vwap"] = (tp * v).groupby(day).cumsum() / v.groupby(day).cumsum().replace(0, np.nan)
    else:
        df["vwap"] = (tp * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    df["vwap"] = df["vwap"].fillna(c)
    return df


# --------------------------------------------------------------------------
# Swing points and support / resistance levels
# --------------------------------------------------------------------------
def find_pivots(high: np.ndarray, low: np.ndarray, left: int, right: int) -> Tuple[List[Pivot], List[Pivot]]:
    w = left + right + 1
    if len(high) < w:
        return [], []
    hi_idx = np.where(sliding_window_view(high, w).argmax(axis=1) == left)[0] + left
    lo_idx = np.where(sliding_window_view(low, w).argmin(axis=1) == left)[0] + left
    return [(int(i), float(high[i])) for i in hi_idx], [(int(i), float(low[i])) for i in lo_idx]


def cluster_levels(pivots: List[Pivot], tol: float) -> List[Tuple[float, int]]:
    """Merge nearby swing prices into levels -> [(price, touches)]."""
    prices = sorted(p for _, p in pivots)
    levels, bucket = [], []
    for p in prices:
        if bucket and p - bucket[-1] > tol:
            levels.append((float(np.mean(bucket)), len(bucket)))
            bucket = []
        bucket.append(p)
    if bucket:
        levels.append((float(np.mean(bucket)), len(bucket)))
    return levels


# --------------------------------------------------------------------------
# Individual signals (each returns score, notes)
# --------------------------------------------------------------------------
def macd_signal(w: pd.DataFrame, cfg: Config):
    """Counts only around a crossover (a reversal sign), and only as much as
    the momentum behind it: how far the histogram swung through zero compared
    with its usual size. Weak, drifting crosses score nothing."""
    hist = w["macd_hist"].values
    sd = w["hist_sd"].values[-1]
    if len(hist) < 5 or np.isnan(sd) or sd <= 0:
        return 0.0, []
    up = hist[-1] > 0 and (hist[-4:-1] <= 0).any()
    down = hist[-1] < 0 and (hist[-4:-1] >= 0).any()
    if not (up or down):
        return 0.0, []
    momentum = abs(hist[-1] - hist[-4]) / sd
    strength = float(np.clip(momentum / cfg.macd_full_momentum, 0, 1))
    if strength < cfg.macd_min_strength:
        return 0.0, []
    return (strength, [f"MACD bullish cross ({'strong' if strength > 0.66 else 'moderate'})"]) if up else \
           (-strength, [f"MACD bearish cross ({'strong' if strength > 0.66 else 'moderate'})"])


def bollinger_signal(w: pd.DataFrame):
    """Reversal signal at the edges of the bands: price reaching the lower
    band is a possible turn up (stronger once it closes back inside and
    rises), the upper band a possible turn down. Nothing in between. The
    bands are also used as price targets for open trades (strategy.py)."""
    c, lo, hi = w["close"].values, w["low"].values, w["high"].values
    up, dn = w["bb_upper"].values, w["bb_lower"].values
    if np.isnan(up[-1]) or np.isnan(up[-3]):
        return 0.0, []
    at_low, at_high = (lo[-3:] <= dn[-3:]).any(), (hi[-3:] >= up[-3:]).any()
    if at_low and not at_high:
        if c[-1] > dn[-1] and c[-1] > c[-2]:
            return 0.9, ["Bollinger: turning up off the lower band"]
        return 0.5, ["Bollinger: at the lower band"]
    if at_high and not at_low:
        if c[-1] < up[-1] and c[-1] < c[-2]:
            return -0.9, ["Bollinger: turning down off the upper band"]
        return -0.5, ["Bollinger: at the upper band"]
    return 0.0, []


def vwap_signal(w: pd.DataFrame):
    c, vw, atr = w["close"].values, w["vwap"].values, w["atr"].values[-1]
    s = 0.7 * float(np.clip((c[-1] - vw[-1]) / max(atr, 1e-9), -1, 1))
    notes = []
    if c[-1] > vw[-1] and c[-2] <= vw[-2]:
        s += 0.3
        notes.append("Reclaimed VWAP")
    elif c[-1] < vw[-1] and c[-2] >= vw[-2]:
        s -= 0.3
        notes.append("Lost VWAP")
    return float(np.clip(s, -1, 1)), notes


def support_resistance_signal(w: pd.DataFrame, highs: List[Pivot], lows: List[Pivot]):
    o, h, l, c = (w[k].values for k in ("open", "high", "low", "close"))
    atr = w["atr"].values[-1]
    vol, vol_ma = w["volume"].values[-1], w["vol_ma"].values[-1]
    levels = cluster_levels(highs + lows, 0.5 * atr)
    if not levels:
        return 0.0, []
    prev = c[-2]
    below = [lv for lv in levels if lv[0] < prev]
    above = [lv for lv in levels if lv[0] >= prev]
    strong = lambda touches: min(1.0, 0.6 + 0.2 * (touches - 1))
    vol_ok = 1.0 if (not np.isnan(vol_ma) and vol > 1.2 * vol_ma) else 0.8

    if above:
        r, t = above[0]
        if c[-1] > r + 0.1 * atr:
            return strong(t) * vol_ok, [f"Breakout above resistance {r:.2f}"]
        if h[-1] >= r - 0.3 * atr and c[-1] < o[-1] and c[-1] < r:
            return -0.7 * strong(t), [f"Rejected at resistance {r:.2f}"]
    if below:
        s_, t = below[-1]
        if c[-1] < s_ - 0.1 * atr:
            return -strong(t) * vol_ok, [f"Breakdown below support {s_:.2f}"]
        if l[-1] <= s_ + 0.3 * atr and c[-1] > o[-1] and c[-1] > s_:
            return 0.7 * strong(t), [f"Bounce off support {s_:.2f}"]
    return 0.0, []


def candlestick_signal(w: pd.DataFrame):
    """Engulfing, hammer / shooting star, morning / evening star, doji,
    three soldiers / crows. Reversal patterns need a prior move to reverse."""
    if len(w) < 8:
        return 0.0, []
    o, h, l, c = (w[k].values for k in ("open", "high", "low", "close"))
    atr = max(w["atr"].values[-1], 1e-9)
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-9)
    upper = h - np.maximum(c, o)
    lower = np.minimum(c, o) - l
    green, red = c > o, c < o
    drift = (c[-2] - c[-7]) / atr
    down, up = drift < -0.5, drift > 0.5
    found: List[Tuple[float, str]] = []
    big = rng[-1] >= 0.5 * atr

    if big and red[-2] and green[-1] and c[-1] >= o[-2] and o[-1] <= c[-2] and body[-1] > body[-2]:
        found.append((0.8 if down else 0.4, "Bullish engulfing"))
    if big and green[-2] and red[-1] and c[-1] <= o[-2] and o[-1] >= c[-2] and body[-1] > body[-2]:
        found.append((-0.8 if up else -0.4, "Bearish engulfing"))

    if big and body[-1] <= 0.35 * rng[-1] and lower[-1] >= 2 * body[-1] and upper[-1] <= 0.25 * rng[-1]:
        if down:
            found.append((0.6, "Hammer"))
        elif up:
            found.append((-0.3, "Hanging man"))
    if big and body[-1] <= 0.35 * rng[-1] and upper[-1] >= 2 * body[-1] and lower[-1] <= 0.25 * rng[-1]:
        if up:
            found.append((-0.6, "Shooting star"))
        elif down:
            found.append((0.3, "Inverted hammer"))

    mid3 = (o[-3] + c[-3]) / 2
    if red[-3] and body[-3] > 0.6 * atr and body[-2] < 0.35 * body[-3] and green[-1] and c[-1] > mid3:
        found.append((0.9, "Morning star"))
    if green[-3] and body[-3] > 0.6 * atr and body[-2] < 0.35 * body[-3] and red[-1] and c[-1] < mid3:
        found.append((-0.9, "Evening star"))

    if big and body[-1] <= 0.1 * rng[-1]:
        if up:
            found.append((-0.3, "Doji after rally"))
        elif down:
            found.append((0.3, "Doji after selloff"))

    if green[-3:].all() and c[-1] > c[-2] > c[-3] and (body[-3:] > 0.4 * atr).all():
        found.append((0.6, "Three white soldiers"))
    if red[-3:].all() and c[-1] < c[-2] < c[-3] and (body[-3:] > 0.4 * atr).all():
        found.append((-0.6, "Three black crows"))

    if not found:
        return 0.0, []
    best = max(found, key=lambda x: abs(x[0]))
    return best[0], [best[1]]


def chart_pattern_signal(w: pd.DataFrame, highs: List[Pivot], lows: List[Pivot]):
    """Double top / bottom, head & shoulders (and inverse), squeeze breakout,
    plus swing structure (higher highs + higher lows, or the opposite)."""
    h, l, c = w["high"].values, w["low"].values, w["close"].values
    n = len(w)
    atr = max(w["atr"].values[-1], 1e-9)
    tol = 0.6 * atr
    found: List[Tuple[float, str]] = []

    def fresh_break(level: float, direction: int) -> float:
        """1.0 if the close crossed the neckline in the last 4 bars, 0.3 if
        it crossed earlier, 0.4-strength 'forming' handled by the caller."""
        if direction < 0 and c[-1] < level:
            return 1.0 if (c[-5:-1] >= level).any() else 0.3
        if direction > 0 and c[-1] > level:
            return 1.0 if (c[-5:-1] <= level).any() else 0.3
        return 0.0

    # double top
    if len(highs) >= 2:
        (i1, p1), (i2, p2) = highs[-2], highs[-1]
        if abs(p1 - p2) <= tol and i2 - i1 >= 5 and n - 1 - i2 <= 25 and h[i2:].max() <= max(p1, p2) + tol:
            neck = l[i1:i2 + 1].min()
            if min(p1, p2) - neck >= 2 * atr:
                k = fresh_break(neck, -1)
                if k:
                    found.append((-k, "Double top confirmed"))
                elif c[-1] < p2 - atr:
                    found.append((-0.4, "Double top forming"))
    # double bottom
    if len(lows) >= 2:
        (i1, p1), (i2, p2) = lows[-2], lows[-1]
        if abs(p1 - p2) <= tol and i2 - i1 >= 5 and n - 1 - i2 <= 25 and l[i2:].min() >= min(p1, p2) - tol:
            neck = h[i1:i2 + 1].max()
            if neck - max(p1, p2) >= 2 * atr:
                k = fresh_break(neck, +1)
                if k:
                    found.append((k, "Double bottom confirmed"))
                elif c[-1] > p2 + atr:
                    found.append((0.4, "Double bottom forming"))
    # head and shoulders
    if len(highs) >= 3:
        (i1, p1), (i2, p2), (i3, p3) = highs[-3:]
        if p2 > p1 + tol and p2 > p3 + tol and abs(p1 - p3) <= 1.5 * tol and n - 1 - i3 <= 25:
            neck = l[i1:i3 + 1].min()
            k = fresh_break(neck, -1)
            if k:
                found.append((-k, "Head & shoulders confirmed"))
            elif c[-1] < p3 - atr:
                found.append((-0.4, "Head & shoulders forming"))
    # inverse head and shoulders
    if len(lows) >= 3:
        (i1, p1), (i2, p2), (i3, p3) = lows[-3:]
        if p2 < p1 - tol and p2 < p3 - tol and abs(p1 - p3) <= 1.5 * tol and n - 1 - i3 <= 25:
            neck = h[i1:i3 + 1].max()
            k = fresh_break(neck, +1)
            if k:
                found.append((k, "Inverse head & shoulders confirmed"))
            elif c[-1] > p3 + atr:
                found.append((0.4, "Inverse head & shoulders forming"))
    # volatility squeeze -> range breakout (flags, triangles, tight ranges)
    bw = w["bb_width"].values
    if n >= 60 and not np.isnan(bw[-60:]).any():
        if bw[-2] <= np.percentile(bw[-60:], 25):
            if c[-1] > h[-21:-1].max():
                found.append((0.8, "Squeeze breakout up"))
            elif c[-1] < l[-21:-1].min():
                found.append((-0.8, "Squeeze breakdown"))

    structure = 0.0
    if len(highs) >= 2 and len(lows) >= 2:
        hh, hl = highs[-1][1] > highs[-2][1], lows[-1][1] > lows[-2][1]
        if hh and hl:
            structure = 0.4
        elif not hh and not hl:
            structure = -0.4

    notes = []
    pattern = 0.0
    if found:
        pattern, name = max(found, key=lambda x: abs(x[0]))
        notes.append(name)
    return float(np.clip(pattern + structure, -1, 1)), notes


def rsi_levels(momentum: float, cfg: Config) -> Tuple[float, float]:
    """Overbought and oversold lines for the current momentum. At normal
    momentum they are cfg.rsi_overbought / cfg.rsi_oversold (78 / 22). In a
    strong move they sit further out, because RSI can stay extreme while a
    trend runs; in a quiet market they sit closer in."""
    span = max(cfg.rsi_strong_momentum - cfg.rsi_normal_momentum, 1e-9)
    shift = cfg.rsi_momentum_shift * float(np.clip((abs(momentum) - cfg.rsi_normal_momentum) / span, -1, 1))
    return cfg.rsi_overbought + shift, cfg.rsi_oversold - shift


def rsi_signal(w: pd.DataFrame, cfg: Config):
    """Only speaks at extremes: at or above the overbought line it points
    down, at or below the oversold line it points up, more strongly the
    further past the line. The lines move with momentum (rsi_levels). Used
    for quick reversal scalps."""
    r = w["rsi"].values[-3:]
    ob, os_ = rsi_levels(float(w["mom"].values[-1]), cfg)
    hi, lo = float(r.max()), float(r.min())
    if hi >= ob and not lo <= os_:
        return -(0.6 + 0.4 * float(np.clip((hi - ob) / 10, 0, 1))), ["RSI overbought"]
    if lo <= os_ and not hi >= ob:
        return 0.6 + 0.4 * float(np.clip((os_ - lo) / 10, 0, 1)), ["RSI oversold"]
    return 0.0, []


def volume_signal(w: pd.DataFrame):
    """Volume building over time means momentum behind the current move;
    volume fading means the move is running out of fuel. Positive = bullish
    (rising volume on an up-move, or fading volume on a down-move)."""
    c = w["close"].values
    if len(c) < 8:
        return 0.0, []
    atr = max(w["atr"].values[-1], 1e-9)
    move = (c[-1] - c[-6]) / atr
    trend = float(w["vol_trend"].values[-1])
    if abs(move) < 0.5 or abs(trend) < 0.1:
        return 0.0, []
    score = float(np.sign(move) * np.clip(1.5 * trend, -1, 1))
    side = "rise" if move > 0 else "drop"
    return score, [f"Volume building on the {side}" if trend > 0 else f"Volume fading on the {side}"]


def ma_cross_signal(w: pd.DataFrame, cfg: Config):
    """Price crossing its moving average: up through it is bullish, down
    through it bearish. Like MACD it only speaks at the cross (and for a few
    bars after, while price stays on the new side), stronger the further
    price has moved beyond the line."""
    if "ma" not in w:
        return 0.0, []
    c, ma = w["close"].values, w["ma"].values
    n = cfg.ma_cross_bars
    if len(c) < n + 2 or np.isnan(ma[-n - 1:]).any():
        return 0.0, []
    side = np.sign(c[-n - 1:] - ma[-n - 1:])
    now = side[-1]
    if now == 0 or not (side[:-1] == -now).any() or side[-2] == -now and abs(c[-1] - ma[-1]) < 0.05 * max(w["atr"].values[-1], 1e-9):
        return 0.0, []
    beyond = abs(c[-1] - ma[-1]) / max(w["atr"].values[-1], 1e-9)
    return float(now * (0.6 + 0.4 * np.clip(beyond, 0, 1))), [f"Crossed {'above' if now > 0 else 'below'} the {cfg.ma_period} moving average"]


def trend_signal(w: pd.DataFrame):
    c, ef, es, et = (w[k].values[-1] for k in ("close", "ema_fast", "ema_slow", "ema_trend"))
    s = 0.5 * np.sign(c - et) + 0.5 * np.sign(ef - es)
    return float(s), []


# --------------------------------------------------------------------------
# Reversal detection
# --------------------------------------------------------------------------
def reversal_evidence(w: pd.DataFrame, comps: Dict[str, float], highs: List[Pivot], lows: List[Pivot],
                      right: int) -> Tuple[List[str], List[str]]:
    """Independent clues that the current move is turning.
    Returns (bearish_clues, bullish_clues). Bearish clues are reasons to sell
    calls; bullish clues are reasons to sell puts."""
    bear, bull = [], []
    rsi, c, vw = (w[k].values for k in ("rsi", "close", "vwap"))
    n = len(w)

    if comps["candles"] <= -0.5:
        bear.append("bearish candle pattern")
    if comps["candles"] >= 0.5:
        bull.append("bullish candle pattern")

    if comps["macd"] <= -0.3:
        bear.append("MACD crossed down with momentum")
    if comps["macd"] >= 0.3:
        bull.append("MACD crossed up with momentum")

    if comps["rsi"] <= -0.6:
        bear.append("RSI at overbought extreme")
    if comps["rsi"] >= 0.6:
        bull.append("RSI at oversold extreme")
    # divergence: price makes a new extreme, RSI does not
    if len(highs) >= 2:
        (i1, p1), (i2, p2) = highs[-2], highs[-1]
        if p2 > p1 and rsi[i2] < rsi[i1] - 3 and n - 1 - i2 <= right + 5:
            bear.append("bearish RSI divergence")
    if len(lows) >= 2:
        (i1, p1), (i2, p2) = lows[-2], lows[-1]
        if p2 < p1 and rsi[i2] > rsi[i1] + 3 and n - 1 - i2 <= right + 5:
            bull.append("bullish RSI divergence")

    if comps["support_resistance"] <= -0.4:
        bear.append("rejection / breakdown at key level")
    if comps["support_resistance"] >= 0.4:
        bull.append("bounce / breakout at key level")

    if comps["bollinger"] <= -0.5:
        bear.append("upper Bollinger band reached")
    if comps["bollinger"] >= 0.5:
        bull.append("lower Bollinger band reached")

    if c[-1] < vw[-1] and c[-2] >= vw[-2]:
        bear.append("lost VWAP")
    if c[-1] > vw[-1] and c[-2] <= vw[-2]:
        bull.append("reclaimed VWAP")

    if comps["chart_patterns"] <= -0.7:
        bear.append("bearish chart pattern")
    if comps["chart_patterns"] >= 0.7:
        bull.append("bullish chart pattern")

    if comps.get("ma_cross", 0.0) <= -0.5:
        bear.append("crossed below the moving average")
    if comps.get("ma_cross", 0.0) >= 0.5:
        bull.append("crossed above the moving average")

    if comps["volume"] <= -0.4:
        bear.append("volume turning against the rise")
    if comps["volume"] >= 0.4:
        bull.append("volume turning against the drop")
    return bear, bull


# --------------------------------------------------------------------------
# Composite
# --------------------------------------------------------------------------
@dataclass
class Snapshot:
    time: pd.Timestamp
    price: float
    atr: float
    score: float                       # -1 (bearish) .. +1 (bullish)
    components: Dict[str, float]
    notes: List[str] = field(default_factory=list)
    bearish_reversal: List[str] = field(default_factory=list)
    bullish_reversal: List[str] = field(default_factory=list)
    extras: Dict[str, float] = field(default_factory=dict)   # raw readings for the trade journal

    def agreeing(self, direction: int) -> int:
        return sum(1 for v in self.components.values() if v * direction > 0.2)

    def describe(self) -> str:
        parts = ", ".join(f"{k}={v:+.2f}" for k, v in self.components.items())
        return f"score={self.score:+.2f} [{parts}] {'; '.join(self.notes)}"


def composite(comps: Dict[str, float], weights: Dict[str, float]) -> float:
    total = sum(weights.get(k, 0.0) for k in comps) or 1.0
    return sum(weights.get(k, 0.0) * v for k, v in comps.items()) / total


def evaluate(df: pd.DataFrame, cfg: Config, tf: int = None) -> Snapshot:
    """Score the most recent bar of an indicator-enriched frame. `tf` is the
    bar size in minutes (picks that timeframe's learned weights)."""
    w = df.iloc[-cfg.lookback_bars:]
    highs, lows = find_pivots(w["high"].values, w["low"].values, cfg.pivot_left, cfg.pivot_right)

    comps, notes = {}, []
    for name, fn in (
        ("macd", lambda: macd_signal(w, cfg)),
        ("bollinger", lambda: bollinger_signal(w)),
        ("vwap", lambda: vwap_signal(w)),
        ("support_resistance", lambda: support_resistance_signal(w, highs, lows)),
        ("candles", lambda: candlestick_signal(w)),
        ("chart_patterns", lambda: chart_pattern_signal(w, highs, lows)),
        ("rsi", lambda: rsi_signal(w, cfg)),
        ("trend", lambda: trend_signal(w)),
        ("volume", lambda: volume_signal(w)),
        ("ma_cross", lambda: ma_cross_signal(w, cfg)),
    ):
        s, nts = fn()
        comps[name] = float(s)
        notes += nts

    score = composite(comps, adaptive.component_weights(cfg, tf or cfg.bar_minutes))
    bear, bull = reversal_evidence(w, comps, highs, lows, cfg.pivot_right)
    last = w.iloc[-1]
    atr_ = max(float(last["atr"]), 1e-9)
    vol_ma = float(last["vol_ma"]) if not np.isnan(last["vol_ma"]) and last["vol_ma"] > 0 else np.nan
    extras = {
        "rsi": float(last["rsi"]),
        "atr_pct": atr_ / float(last["close"]),
        "bb_width": float(last["bb_width"]) if not np.isnan(last["bb_width"]) else 0.0,
        "vol_ratio": float(last["volume"] / vol_ma) if vol_ma == vol_ma else 1.0,
        "vwap_dist_atr": float((last["close"] - last["vwap"]) / atr_),
        "vol_trend": float(last["vol_trend"]),
        "mom": float(last["mom"]),
        "bar_dir": float(np.sign(last["close"] - last["open"])),
        # band levels, used as price targets
        "ma": float(last["ma"]) if "ma" in w and last["ma"] == last["ma"] else float("nan"),
        "bb_upper": float(last["bb_upper"]), "bb_lower": float(last["bb_lower"]), "bb_mid": float(last["bb_mid"]),
    }
    extras["rsi_ob"], extras["rsi_os"] = rsi_levels(extras["mom"], cfg)      # where the RSI lines sit right now
    extras.update({k: float(last[k]) for k in w.columns if k.startswith("q_")})   # statistical inputs (quant.py)
    width = extras["bb_upper"] - extras["bb_lower"]
    extras["pctb"] = float((last["close"] - extras["bb_lower"]) / width) if width == width and width > 0 else 0.5
    return Snapshot(time=w.index[-1], price=float(w["close"].values[-1]), atr=float(w["atr"].values[-1]),
                    score=float(score), components=comps, notes=notes,
                    bearish_reversal=bear, bullish_reversal=bull, extras=extras)
