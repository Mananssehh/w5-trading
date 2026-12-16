"""The signal: one number from -100 (bearish) to +100 (bullish), built from
every reading on every timeframe. This module only reads the market. It knows
nothing about options or orders:

    number_signal.py   what is the market likely to do?      (this file; fitted by fit_number.py)
    contracts.py       which option fits that view?           (greeks, pricing, liquidity)
    bot.py broker      placing and working the orders         (AlpacaBroker)
    strategy.py        when to open, hold and close a trade, using the three above
"""
import json
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from config import Config
from mtf import HTFContext, tf_label
from signals import Snapshot

_NUMBER = {}
PRECOMPUTED = None      # backtests only: {bar time: number}, worked out for the whole file in one go (much faster)
_NICE = {"x_rsi": "RSI", "x_pctb": "band position", "x_vwap_dist_atr": "distance from VWAP", "x_mom": "momentum",
         "x_vol_trend": "volume trend", "x_vol_ratio": "volume", "x_q_ret5": "last 5 min move", "x_q_ret15": "last 15 min move",
         "x_q_ret60": "last hour's move", "x_q_z60": "stretch vs last hour", "x_q_z240": "stretch vs last 4 hours",
         "x_q_from_open": "move since the open", "x_q_gap": "overnight gap", "x_q_or_pos": "position vs opening range",
         "x_q_rel15": "vs partner index (15 min)", "x_q_rel60": "vs partner index (1 hour)"}


def _number_model(cfg: Config) -> Optional[dict]:
    path = cfg.number_model_file
    if path not in _NUMBER:
        try:
            with open(path) as f:
                _NUMBER[path] = json.load(f)
        except (OSError, ValueError):
            _NUMBER[path] = None
    return _NUMBER[path]


def _nice(name: str) -> str:
    col, _, _band = name.partition("|")
    for suffix, label in (("_390m", "daily "), ("_15m", "15m "), ("_5m", "5m "), ("_1m", "1m ")):
        if col.endswith(suffix):
            return label + _NICE.get(col[: -len(suffix)], col[: -len(suffix)].replace("_", " "))
    return ("1m " if col in ("x_rsi", "x_pctb") else "") + _NICE.get(col, col.replace("_", " "))


def market_pressure(snap: Snapshot, htf: Optional[HTFContext], cfg: Config, now=None) -> Tuple[float, list]:
    """The single number: every signal on every timeframe, weighted and
    added up. -100 (everything bearish) .. +100 (everything bullish).
    Also returns the biggest contributors, for the log.

    The weights come from fit_number.py, which measured on years of price
    history what each reading was followed by. Readings that say how far
    price is from normal (RSI, band position, distance from VWAP, stretch...)
    have a separate weight for each band of values, so an extreme reading can
    count for much more than a mild one."""
    if PRECOMPUTED is not None:
        v = PRECOMPUTED.get(snap.time)
        if v is not None:
            return float(v), []
    model = _number_model(cfg)
    if model is None or htf is None:
        return _hand_pressure(snap, htf, cfg)
    import direction
    feats = direction.bar_features(snap, htf, now if now is not None else snap.time + pd.Timedelta(minutes=cfg.bar_minutes))
    w, total, parts = model["weights"], 0.0, []
    for name, edges in model["edges"].items():                  # banded readings
        v = feats.get(name)
        if v is None or v != v:
            continue
        key = f"{name}|{int(np.searchsorted(edges, v, side='right'))}"
        c = w.get(key, 0.0)
        total += c
        if c:
            parts.append((c, _nice(name) + (f" {v:.0f}" if "rsi" in name else "")))
    for name, c in w.items():                                    # plain signals
        if "|" not in name and feats.get(name):
            total += c * feats[name]
            parts.append((c * feats[name], _nice(name)))
    number = float(np.clip(100 * (total - model["center"]) / model["scale"], -100, 100))
    tree = _number_tree(cfg)
    if tree is not None:                                         # stronger model decides the number itself
        row = np.array([[feats.get(c, np.nan) if feats.get(c) is not None else np.nan for c in tree["columns"]]], dtype=float)
        p = float(tree["model"].predict_proba(row)[0, 1])
        number = float(np.clip(100 * (p - tree["center"]) / tree["scale"], -100, 100))
    parts.sort(key=lambda p: -abs(p[0]))
    return number, [f"{name} {'+' if v > 0 else '-'}" for v, name in parts[:4]]


def _number_tree(cfg: Config) -> Optional[dict]:
    path = cfg.number_tree_file
    if path not in _NUMBER:
        try:
            import joblib
            _NUMBER[path] = joblib.load(path) if path else None
        except Exception:
            _NUMBER[path] = None
    return _NUMBER[path]


def _hand_pressure(snap: Snapshot, htf: Optional[HTFContext], cfg: Config) -> Tuple[float, list]:
    """Fallback when there is no fitted model: hand-set weights."""
    frames = {cfg.bar_minutes: snap, **(htf.snaps if htf is not None else {})}
    total, wsum, parts = 0.0, 0.0, []
    for tf, s in frames.items():
        wt = cfg.pressure_tf_weights.get(tf, 0.2)
        vals = dict(s.components)
        vals["clues"] = float(np.clip((len(s.bullish_reversal) - len(s.bearish_reversal)) / 3, -1, 1))
        for k, v in vals.items():
            wgt = wt * cfg.pressure_weights.get(k, 0.0)
            total, wsum = total + wgt * v, wsum + wgt
            if wgt * abs(v) > 0:
                parts.append((wgt * v, f"{tf_label(tf)} {k.replace('_', ' ')}"))
    number = float(np.clip(100 * cfg.pressure_gain * total / wsum, -100, 100)) if wsum else 0.0
    parts.sort(key=lambda p: -abs(p[0]))
    return number, [f"{name} {'+' if v > 0 else '-'}" for v, name in parts[:4]]


def pressure_word(p: float, cfg: Config) -> str:
    return "continuation" if p >= cfg.continuation_level else "reversal" if p <= cfg.reversal_level else "neutral"
