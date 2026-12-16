"""Trade journal: records every alert and every trade together with the
signal values that were showing at entry, so a model can later learn which
conditions lead to wins (see train_model.py).

Signal values are stored "direction-aligned": positive means the signal
supported the trade (bullish for a call, bearish for a put), negative means
it was against it.

    journal/alerts.jsonl   every buy/sell alert, traded or not (live bot)
    journal/trades.jsonl   every closed trade with features + outcome (live bot)
    journal/orders.jsonl   every order sent to the broker: price, size, fill, status (live bot)
    journal_backtest/trades.jsonl   same, from backtest.py (modelled prices)
"""
import json
import os
import re
from typing import Optional

import pandas as pd

from config import Config
from signals import Snapshot

LIVE_DIR = "journal"
BACKTEST_DIR = "journal_backtest"


def _clean(note: str) -> str:
    """'Breakout above resistance 477.90' -> 'Breakout above resistance'"""
    return re.sub(r"\s*[\d.]+$", "", note).strip()


def build_features(symbol: str, right: str, snap: Snapshot, htf, now: pd.Timestamp, cfg: Config) -> dict:
    d = 1 if right == "CALL" else -1
    base = f"{cfg.bar_minutes}m"
    f = {
        "symbol": symbol, "right": right,
        "minute_of_day": int(now.hour * 60 + now.minute - 570),   # minutes since 09:30
        "weekday": int(now.dayofweek),
        f"score_{base}": round(snap.score * d, 4),
        f"agree_{base}": snap.agreeing(d),
        "clues_for": len(snap.bullish_reversal if d == 1 else snap.bearish_reversal),
        "clues_against": len(snap.bearish_reversal if d == 1 else snap.bullish_reversal),
    }
    for k, v in snap.components.items():
        f[f"{k}_{base}"] = round(v * d, 4)
    x = snap.extras
    if x:
        f["rsi_lean"] = round((x["rsi"] - 50) * d, 2)
        f["vwap_dist_atr"] = round(x["vwap_dist_atr"] * d, 3)
        f["atr_pct"] = round(x["atr_pct"], 5)
        f["bb_width"] = round(x["bb_width"], 5)
        f["vol_ratio"] = round(x["vol_ratio"], 3)
    # market regime at entry, NOT direction-aligned (weekly_report.py compares these with the backtest)
    vr = x.get("q_volreg") if x else None
    f["regime_volreg"] = round(float(vr), 3) if vr is not None and vr == vr else None     # volatility vs its 10-day norm
    f["regime_atr_bp"] = round(1e4 * snap.atr / snap.price, 2) if snap.price else None    # 1-minute ATR in basis points
    alerts = [f"{base} {_clean(n)}" for n in snap.notes]
    if htf is not None:
        f["htf_blend"] = round(htf.score * d, 4)
        for tf, s in htf.snaps.items():
            f[f"score_{tf}m"] = round(s.score * d, 4)
            for k, v in s.components.items():
                f[f"{k}_{tf}m"] = round(v * d, 4)
            alerts += [f"{'daily' if tf >= 390 else str(tf) + 'm'} {_clean(n)}" for n in s.notes]
            f["clues_for"] += len(s.bullish_reversal if d == 1 else s.bearish_reversal)
            f["clues_against"] += len(s.bearish_reversal if d == 1 else s.bullish_reversal)
        daily = htf.snaps.get(390)
        if daily is not None:
            f["regime_daily_trend"] = round(float(daily.components.get("trend", 0.0)), 3)   # + = daily uptrend
    f["alerts"] = "|".join(sorted(set(alerts)))
    return f


def vote_features(model, right: str) -> dict:
    """Each signal model's vote at entry, direction-aligned (positive = it
    agreed with the trade). Lets adaptive.py re-weight the signals."""
    votes = getattr(model, "last_votes", None)
    if not votes:
        return {}
    d = 1 if right == "CALL" else -1
    return {f"vote_{k}": round(v * d, 4) for k, v in votes.items()}


def trade_record(pos, exit_price: float, exit_time: pd.Timestamp, reason: str, commission: float) -> dict:
    qty0 = getattr(pos, "qty0", 0) or pos.qty                         # contracts bought
    proceeds = getattr(pos, "realized", 0.0) + pos.qty * exit_price   # partial sales + what is sold now
    avg_exit = proceeds / qty0
    pnl = (proceeds - qty0 * pos.entry_price) * 100 - 2 * commission * qty0
    low = min(pos.trough_price or pos.entry_price, exit_price)
    high = max(pos.peak_price, exit_price)
    rec = dict(
        entry_time=str(pos.entry_time), exit_time=str(exit_time), underlying=pos.underlying,
        contract=pos.contract, strike=pos.strike, qty=qty0,
        entry=round(pos.entry_price, 2), exit=round(avg_exit, 2),          # exit = average over all sales
        final_exit=round(exit_price, 2), partials=getattr(pos, "ladder_done", 0),
        mode=getattr(pos, "mode", ""), setup=getattr(pos, "setup", ""),
        pnl=round(pnl, 2), ret_pct=round(100 * (avg_exit / pos.entry_price - 1), 1),
        win=int(pnl > 0),
        minutes=int((exit_time - pos.entry_time).total_seconds() // 60),
        best_pct=round(100 * (high / pos.entry_price - 1), 1),    # most it was up
        worst_pct=round(100 * (low / pos.entry_price - 1), 1),    # most it was down
        reason=reason, reason_type=re.sub(r" \(.*", "", reason.split(":")[0]),
    )
    rec.update(pos.features or {})
    rec.setdefault("right", pos.right)
    return rec


class ClueTracker:
    """Scores exit warnings after the fact. Each time warnings show against an
    open trade it remembers the price; `minutes` later it records how far the
    underlying moved. saved_atr > 0 means price kept going against the
    position, so the warning was right."""

    def __init__(self, minutes: int, sink):
        self.minutes, self.sink = pd.Timedelta(minutes=minutes), sink
        self.pending, self.last = [], {}

    def add(self, symbol, now, direction, price, atr, clues, exited=False, reason_type=""):
        from adaptive import clue_type
        if not clues and not exited:
            return
        self.pending.append(dict(time=now, symbol=symbol, direction=direction, price=price, atr=max(atr, 1e-9),
                                 types="|".join(sorted({clue_type(c) for c in clues})), n_clues=len(clues),
                                 exited=int(exited), reason_type=reason_type))

    def update(self, symbol, now, price):
        keep = []
        for p in self.pending:
            if p["symbol"] != symbol:
                keep.append(p)
                continue
            new_day = now.normalize() != p["time"].normalize()
            if not new_day and now - p["time"] < self.minutes:
                keep.append(p)
                continue
            ref = self.last.get(symbol, price) if new_day else price
            rec = {k: p[k] for k in ("symbol", "direction", "types", "n_clues", "exited", "reason_type")}
            rec["time"] = str(p["time"])
            rec["saved_atr"] = round(-(ref - p["price"]) * p["direction"] / p["atr"], 3)
            self.sink(rec)
        self.pending = keep
        self.last[symbol] = price


def _append(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


def log_trade(rec: dict, folder: str = LIVE_DIR) -> None:
    _append(os.path.join(folder, "trades.jsonl"), rec)


def log_skipped(rec: dict, folder: str = LIVE_DIR) -> None:
    """A trade a filter blocked, followed on paper to its exit."""
    _append(os.path.join(folder, "skipped.jsonl"), rec)


_order_lock = __import__("threading").Lock()


def log_order(rec: dict, folder: str = LIVE_DIR) -> None:
    """Every order sent to the broker and how it ended (journal/orders.jsonl).
    Called from background threads too, hence the lock."""
    rec = dict(time=str(pd.Timestamp.now(tz="America/New_York").tz_localize(None)), **rec)
    with _order_lock:
        _append(os.path.join(folder, "orders.jsonl"), rec)


def log_clue(rec: dict, folder: str = LIVE_DIR) -> None:
    _append(os.path.join(folder, "clues.jsonl"), rec)


def log_alert(kind: str, symbol: str, action: str, now: pd.Timestamp, price: float,
              features: Optional[dict] = None, detail: str = "", folder: str = LIVE_DIR) -> None:
    """kind: BUY_CALL / BUY_PUT / SELL / HOLD_TIME.  action: what the bot did
    about it (bought, sold, paused, dry_run, skipped: ..., alert_only)."""
    rec = dict(time=str(now), kind=kind, symbol=symbol, action=action, underlying_price=round(price, 2), detail=detail)
    rec.update(features or {})
    _append(os.path.join(folder, "alerts.jsonl"), rec)
