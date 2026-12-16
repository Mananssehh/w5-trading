"""Weekly check: is paper (or live) trading doing what the backtest said it would?

    python weekly_report.py                  # report on everything traded so far
    python weekly_report.py --weeks 4        # only the last 4 weeks
    python weekly_report.py --make-baseline  # rebuild the backtest baseline (see below)

The bot also writes it by itself once a week, after Friday's close, to
journal/reports/weekly_<date>.txt and prints it in the log.

What it compares against
------------------------
backtest_baseline.json, a summary of the simulated trades in journal_backtest/
(made by simulate.py or backtest.py). It is built automatically the first time
the report runs if journal_backtest/ exists. Rebuild it after changing settings
(`--make-baseline`), or the comparison is against a different strategy.
Remember the shipped models were trained on 2010-2023: a backtest over those
years is optimistic, so a gap is expected and the warnings are deliberately
about large, statistically clear gaps.

Warning signs it looks for
--------------------------
1. After 50+ trades: win rate or average return per trade clearly below the
   backtest (one-sided test, about 95% confidence, and a gap big enough to matter).
2. A drawdown bigger than the backtest's worst. Measured the same way for both:
   adding up each trade's % return as if every trade were the same size.
3. A symbol, time of day, entry type, call/put side or signal that keeps
   losing (10+ trades, losing overall, and clearly worse than the backtest).
4. Market regime mismatch: the market the bot is trading now (volatility, daily
   trend) looks unlike the market the backtest was tested on.
Plus fills: how far from the mid price orders filled vs the 1% the backtest assumed.

It only reads files, so it is safe to run while the bot is running.
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd

import journal

BASELINE_FILE = "backtest_baseline.json"
MIN_TRADES = 50          # warning 1 needs at least this many trades
MIN_GROUP = 10           # warning 3: trades in a group before it is judged
SIGNALS = ["macd", "bollinger", "vwap", "support_resistance", "candles", "chart_patterns", "rsi", "trend", "volume"]
TIMEFRAMES = ["1m", "5m", "15m", "390m"]
TF_NAME = {"1m": "1-minute", "5m": "5-minute", "15m": "15-minute", "390m": "daily"}


# ---- reading ------------------------------------------------------------------
def _read_jsonl(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_json(path, lines=True, compression="infer", convert_dates=False)


def read_backtest(folder: str = journal.BACKTEST_DIR) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(folder, "trades.jsonl*")) + glob.glob(os.path.join(folder, "parts", "*_trades.jsonl*")))
    parts = [_read_jsonl(f) for f in files]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _prep(t: pd.DataFrame) -> pd.DataFrame:
    """Columns the checks need, whatever version of the bot wrote the journal."""
    t = t.copy()
    t["entry_time"] = pd.to_datetime(t["entry_time"])
    t = t.sort_values("entry_time").reset_index(drop=True)
    t["ret_pct"] = t["ret_pct"].astype(float)
    t["win"] = t["win"].astype(int)
    if "minute_of_day" not in t:
        t["minute_of_day"] = (t.entry_time.dt.hour * 60 + t.entry_time.dt.minute - 570)
    m = t["minute_of_day"].astype(float)
    t["time_of_day"] = np.select([m < 30, m < 90, m < 270, m < 330], ["09:30-10:00", "10:00-11:00", "11:00-14:00", "14:00-15:00"],
                                 "15:00-16:00")
    if "underlying" not in t and "symbol" in t:
        t["underlying"] = t["symbol"]
    if "regime_atr_bp" not in t and "atr_pct" in t:
        t["regime_atr_bp"] = 1e4 * t["atr_pct"].astype(float)      # older journals: same measure under another name
    return t


# ---- small statistics -----------------------------------------------------------
def _drawdown(ret_pct: pd.Series) -> float:
    """Worst fall of the running sum of per-trade % returns (equal-size trades)."""
    if ret_pct.empty:
        return 0.0
    c = ret_pct.cumsum()
    return float((c - np.maximum.accumulate(np.r_[0.0, c.values])[1:]).min())


def _stats(t: pd.DataFrame) -> dict:
    r = t["ret_pct"]
    return {"trades": int(len(t)), "win_rate": float(t["win"].mean()) if len(t) else 0.0,
            "avg_ret": float(r.mean()) if len(t) else 0.0, "sd_ret": float(r.std(ddof=1)) if len(t) > 1 else 0.0,
            "pnl_per_contract": float((t["pnl"] / t["qty"].clip(lower=1)).mean()) if len(t) else 0.0}


def _groups(t: pd.DataFrame) -> dict:
    """Stats per symbol, time of day, entry type, side, and per supporting signal."""
    out = {}
    for col, label in (("underlying", "symbol"), ("time_of_day", "time of day"), ("setup", "entry type"), ("right", "side")):
        if col in t:
            for key, g in t.groupby(t[col].fillna("-").astype(str)):
                out[f"{label}: {key}"] = _stats(g)
    for s in SIGNALS:
        for tf in TIMEFRAMES:
            col = f"{s}_{tf}"
            if col in t:
                g = t[t[col].astype(float) > 0.2]           # the signal clearly supported the trade
                if len(g):
                    out[f"signal: {s.replace('_', ' ')} ({TF_NAME[tf]}) supporting"] = _stats(g)
    return out


def _regime(t: pd.DataFrame) -> dict:
    out = {}
    for col in ("regime_atr_bp", "regime_volreg"):
        if col in t and t[col].notna().sum() >= 20:
            v = t[col].astype(float).dropna()
            out[col] = {"q10": float(v.quantile(0.10)), "q50": float(v.median()), "q90": float(v.quantile(0.90))}
    if "regime_daily_trend" in t and t["regime_daily_trend"].notna().sum() >= 20:
        out["daily_up_share"] = float((t["regime_daily_trend"].astype(float).dropna() > 0).mean())
    return out


def make_baseline(folder: str = journal.BACKTEST_DIR, path: str = BASELINE_FILE) -> dict:
    bt = read_backtest(folder)
    if bt.empty:
        raise SystemExit(f"No backtest trades found in {folder}/. Run simulate.py (or backtest.py) first.")
    bt = _prep(bt)
    base = {"built": str(pd.Timestamp.now().floor("s")), "source": folder,
            "period": f"{bt.entry_time.min().date()} to {bt.entry_time.max().date()}",
            "overall": _stats(bt), "worst_drawdown_pct": _drawdown(bt["ret_pct"]),
            "groups": _groups(bt), "regime": _regime(bt)}
    with open(path, "w") as f:
        json.dump(base, f, indent=1)
    return base


def load_baseline(path: str = BASELINE_FILE):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    if read_backtest().empty:
        return None
    return make_baseline(path=path)


# ---- the report -------------------------------------------------------------------
def _below(live: dict, base: dict) -> list:
    """Warning 1: clearly worse than the backtest? Returns the reasons."""
    why, n = [], live["trades"]
    p0 = base["win_rate"]
    se = math.sqrt(max(p0 * (1 - p0), 1e-9) / n)
    if live["win_rate"] < p0 - 1.645 * se and p0 - live["win_rate"] >= 0.05:
        why.append(f"win rate {100 * live['win_rate']:.0f}% vs {100 * p0:.0f}% in the backtest")
    sd = live["sd_ret"] or base.get("sd_ret") or 1.0
    se = sd / math.sqrt(n)
    if live["avg_ret"] < base["avg_ret"] - 1.645 * se and base["avg_ret"] - live["avg_ret"] >= 2.0:
        why.append(f"average return per trade {live['avg_ret']:+.1f}% vs {base['avg_ret']:+.1f}% in the backtest")
    return why


def _money(x: float) -> str:
    return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"


def build(weeks: int = 0, folder: str = journal.LIVE_DIR) -> str:
    t = _read_jsonl(os.path.join(folder, "trades.jsonl"))
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    if not t.empty and weeks:
        t = t[pd.to_datetime(t["entry_time"]) >= now - pd.Timedelta(weeks=weeks)]
    L = [f"WEEKLY CHECK, {now.date()}" + (f" (last {weeks} weeks)" if weeks else " (all trades so far)"), "=" * 64]
    if t.empty:
        return "\n".join(L + ["No closed trades in the journal yet."])
    t = _prep(t)
    base = load_baseline()
    live = _stats(t)
    warnings, notes = [], []

    L += [f"Trades: {live['trades']}   won {100 * live['win_rate']:.0f}%   average return per trade {live['avg_ret']:+.1f}%",
          f"Profit after fees: {_money(t.pnl.sum())}   ({_money(live['pnl_per_contract'])} per contract per trade)",
          f"This week: {int((t.entry_time >= now - pd.Timedelta(days=7)).sum())} trades, "
          f"{_money(t[t.entry_time >= now - pd.Timedelta(days=7)].pnl.sum())}"]
    if base:
        b = base["overall"]
        L += [f"Backtest ({base['period']}, {b['trades']} trades): won {100 * b['win_rate']:.0f}%, "
              f"average return per trade {b['avg_ret']:+.1f}%"]
    else:
        L += ["No backtest baseline: run `python simulate.py` (or backtest.py), then `python weekly_report.py "
              "--make-baseline`. Until then only the checks that need no backtest are made."]

    # 1. results vs backtest ------------------------------------------------------
    if base:
        if live["trades"] >= MIN_TRADES:
            for w in _below(live, base["overall"]):
                warnings.append(f"Results below the backtest: {w}.")
        else:
            notes.append(f"Results vs backtest: judged from {MIN_TRADES} trades ({live['trades']} so far).")

    # 2. drawdown -------------------------------------------------------------------
    dd = _drawdown(t["ret_pct"])
    cum = t.pnl.cumsum()
    dd_money = float((cum - np.maximum.accumulate(np.r_[0.0, cum.values])[1:]).min())
    L.append(f"Worst drawdown so far: {dd:.0f} points of summed trade returns ({_money(dd_money)})"
             + (f"; the backtest's worst was {base['worst_drawdown_pct']:.0f}" if base else ""))
    if base and dd < base["worst_drawdown_pct"]:
        warnings.append(f"Drawdown deeper than anything in the backtest ({dd:.0f} vs {base['worst_drawdown_pct']:.0f} points "
                        f"of summed trade returns, {_money(dd_money)}).")

    # 3. something that keeps losing ---------------------------------------------------
    # A group is flagged only if it stands out: losing, clearly worse than the rest of
    # the bot's own trades, and (with a baseline) clearly worse than the same group in
    # the backtest. If everything is worse, warning 1 already says so.
    mine, pockets = _groups(t), []
    for name, g in sorted(mine.items(), key=lambda kv: kv[1]["avg_ret"]):
        if g["trades"] < MIN_GROUP or g["avg_ret"] >= 0 or g["trades"] > 0.8 * live["trades"]:
            continue
        se = (g["sd_ret"] or live["sd_ret"] or 1.0) / math.sqrt(g["trades"])
        bad = g["avg_ret"] < live["avg_ret"] - 1.645 * se
        ref = (base or {}).get("groups", {}).get(name)
        vs = ""
        if ref:
            bad = bad and g["avg_ret"] < ref["avg_ret"] - 1.645 * se
            vs = f" (backtest: {100 * ref['win_rate']:.0f}% won, {ref['avg_ret']:+.1f}% average)"
        if bad:
            pockets.append(f"Keeps losing: {name}: {g['trades']} trades, {100 * g['win_rate']:.0f}% won, "
                           f"{g['avg_ret']:+.1f}% average vs {live['avg_ret']:+.1f}% on all trades{vs}.")
    warnings += pockets[:5]
    if len(pockets) > 5:
        warnings.append(f"...and {len(pockets) - 5} more losing groups (see `python analyze.py`).")

    # 4. regime mismatch ------------------------------------------------------------------
    recent = t[t.entry_time >= now - pd.Timedelta(weeks=4)]
    rg, bg = _regime(recent), (base or {}).get("regime", {})
    labels = {"regime_atr_bp": "1-minute volatility", "regime_volreg": "volatility vs its 10-day norm"}
    for col, lab in labels.items():
        if col in rg and col in bg:
            med, b = rg[col]["q50"], bg[col]
            if not b["q10"] <= med <= b["q90"]:
                warnings.append(f"Market unlike the backtest: {lab} has a median of {med:.2f} over the last 4 weeks, "
                                f"outside the backtest's usual range ({b['q10']:.2f} to {b['q90']:.2f}).")
    if "daily_up_share" in rg and "daily_up_share" in bg and abs(rg["daily_up_share"] - bg["daily_up_share"]) >= 0.25:
        warnings.append(f"Market unlike the backtest: {100 * rg['daily_up_share']:.0f}% of recent trades were taken in a daily "
                        f"uptrend vs {100 * bg['daily_up_share']:.0f}% in the backtest.")
    if base and not rg:
        notes.append("Regime check: needs 20+ trades in the last 4 weeks logged by this version of the bot.")

    # fills ---------------------------------------------------------------------------------
    if "entry_vs_mid_pct" in t and t["entry_vs_mid_pct"].notna().any():
        e = t["entry_vs_mid_pct"].astype(float).mean()
        x = t["exit_vs_mid_pct"].astype(float).mean() if "exit_vs_mid_pct" in t else float("nan")
        L.append(f"Fills: bought {e:+.1f}% and sold {x:+.1f}% from the mid price on average (the backtest assumed +1.0% and -1.0%)")
        if e > 2.0 or x < -2.0:
            warnings.append("Fills cost more than the backtest assumed (over 2% from the mid price): real trading costs "
                            "are eating into the results.")
    if "reason_type" in t:
        n_safety = int((t["reason_type"].astype(str) == "broker safety stop").sum())
        if n_safety:
            notes.append(f"{n_safety} trade(s) were closed by the safety stop at the broker: check the log for why the bot "
                         f"did not sell first.")

    L += ["", f"WARNING SIGNS: {len(warnings)}" if warnings else "WARNING SIGNS: none"]
    L += [f"  ! {w}" for w in warnings]
    if notes:
        L += ["", "Notes:"] + [f"  - {n}" for n in notes]
    L += ["", "Biggest groups (10+ trades):"]
    for name, g in sorted(mine.items(), key=lambda kv: -kv[1]["trades"]):
        if g["trades"] >= MIN_GROUP and not name.startswith("signal"):
            L.append(f"  {name:<32} {g['trades']:>4} trades  {100 * g['win_rate']:>3.0f}% won  {g['avg_ret']:+6.1f}% average")
    return "\n".join(L)


def due(folder: str = journal.LIVE_DIR) -> bool:
    """After Friday's close, or a week since the last weekly report."""
    now = pd.Timestamp.now(tz="America/New_York")
    done = sorted(glob.glob(os.path.join(folder, "reports", "weekly_*.txt")))
    if done and done[-1].endswith(f"weekly_{now.date()}.txt"):
        return False
    if now.dayofweek == 4 and now.hour >= 16:
        return True
    if not done:
        return False
    last = pd.Timestamp(os.path.basename(done[-1])[7:17]).tz_localize("America/New_York")
    return now - last >= pd.Timedelta(days=7)


def write(folder: str = journal.LIVE_DIR, weeks: int = 0) -> str:
    text = build(weeks, folder)
    os.makedirs(os.path.join(folder, "reports"), exist_ok=True)
    day = pd.Timestamp.now(tz="America/New_York").date()
    with open(os.path.join(folder, "reports", f"weekly_{day}.txt"), "w") as f:
        f.write(text + "\n")
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weeks", type=int, default=0, help="only the last N weeks (default: everything)")
    ap.add_argument("--make-baseline", action="store_true", help="rebuild backtest_baseline.json from journal_backtest/")
    a = ap.parse_args()
    if a.make_baseline:
        b = make_baseline()
        print(f"Baseline saved to {BASELINE_FILE}: {b['overall']['trades']} backtest trades, {b['period']}")
    print(write(weeks=a.weeks))
