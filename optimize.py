"""Searches for better entry/exit settings on the downloaded price history.

    python optimize.py cache                 # precompute signals for every file in data/ (slow, once)
    python optimize.py quant                 # refresh only the statistical inputs in an existing cache (fast)
    python optimize.py search  [n | list.json] [out.csv]   # try settings on the tuning years
    python optimize.py validate              # re-test the best ones on years the search never saw
    python optimize.py final                 # run config.py's current settings on everything

Tuning years and held-out years are kept apart so a setting only counts if
it also works on data it was not chosen on.
"""
import glob
import json
import os
import pickle
import random
import re
import sys
from multiprocessing import Pool

import pandas as pd

import journal
from backtest import run_backtest
from config import Config
from mtf import HTFTimeline, resample
from quant import Q_FEATURES, add_quant
from signals import add_indicators, evaluate

LEVELS = {"SPY": 650.0, "QQQ": 600.0}
TUNE_YEARS = {2011, 2014, 2016}
HOLDOUT_YEARS = {2018, 2019, 2020, 2023}
FRESH_YEARS = {2010, 2012, 2013, 2015, 2017}     # never used to choose anything: final confirmation

SPACE = dict(
    reversal_min_evidence=[3.0, 4.0, 5.0, 99.0],          # 99 = reversal exit off
    flip_threshold=[0.20, 0.35, 9.0],                     # 9 = off
    htf_flip=[0.25, 0.40, 9.0],
    take_profit_pct=[0.10, 0.15, 0.20, 0.30, 0.40],
    stop_loss_pct=[0.20, 0.25, 0.35, 0.50],
    trail=[(0.15, 0.15), (0.10, 0.10), (0.25, 0.20), (9.0, 0.20)],   # (start after, give back); 9 = off
    entry_threshold=[0.35, 0.42, 0.50],
    min_agreeing_signals=[5, 6],
    htf_min_score=[0.10, 0.20, 0.30],
    min_hold_minutes=[10, 20],
    entry_cutoff=["", "12:00"],
    hold=[(120, False), (60, True), (120, True)],          # (minutes, sell at that point?)
    delta=[(0.35, 0.65), (0.50, 0.75)],
)


def make_cfg(p: dict) -> Config:
    cfg = Config()
    cfg.fixed_contracts = 4            # base size; the budget rule scales it to 2, 3, 4 or 6
    for k, v in p.items():
        if k == "trail":
            cfg.trail_activate_pct, cfg.trail_pct = v
        elif k == "hold":
            cfg.suggested_hold_minutes, cfg.enforce_hold_limit = v
        elif k == "ride":                     # (initial stop, trailing distance) in ATRs, no target
            cfg.dyn_stop_atr, cfg.dyn_trail_atr = v
            cfg.dyn_target_atr, cfg.dyn_extend_on_strength = 0.0, False
        elif k == "dte":
            cfg.min_dte, cfg.max_dte = v
        elif k == "delta":
            cfg.min_delta, cfg.max_delta = v
            cfg.target_delta = (v[0] + v[1]) / 2
        else:
            setattr(cfg, k, v)
    # numeric "off" values used by the search grids
    if "reversal_min_evidence" in p:
        cfg.reversal_exit = cfg.block_entry_on_reversal = p["reversal_min_evidence"] < 90
    if "flip_threshold" in p or "htf_flip" in p:
        cfg.signal_flip_exit = min(p.get("flip_threshold", 9), p.get("htf_flip", 9)) < 5
    if "trail" in p:
        cfg.trailing_stop = p["trail"][0] < 5
    return cfg


def files(years=None):
    out = []
    for f in sorted(glob.glob("data/*_*.csv")):
        sym, year = re.match(r"(\w+?)_(\d{4})\.csv", os.path.basename(f)).groups()
        if years is None or int(year) in years:
            out.append((sym, int(year), f))
    return out


def build_cache(item):
    sym, year, path = item
    out = f"cache/{sym}_{year}.pkl"
    if os.path.exists(out):
        return out
    cfg = Config()
    bars = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    raw_median = bars["close"].median()
    bars[["open", "high", "low", "close"]] *= LEVELS[sym] / raw_median
    bars = bars.between_time("09:30", "15:59")
    df = add_quant(add_indicators(bars, cfg), cfg, _pair_bars(sym, year, cfg))
    warm = max(cfg.lookback_bars, 60)
    snaps = [evaluate(df.iloc[: i + 1], cfg) if i >= warm else None for i in range(len(df))]
    # daily candles: reach back into the previous year's file so the daily trend is known from day one
    daily = resample(bars, 390)
    prev = f"data/{sym}_{year - 1}.csv"
    if os.path.exists(prev):
        pb = pd.read_csv(prev, parse_dates=["timestamp"]).set_index("timestamp").sort_index().between_time("09:30", "15:59")
        pb[["open", "high", "low", "close"]] *= LEVELS[sym] / raw_median
        daily = pd.concat([resample(pb, 390), daily])
    with open(out + ".tmp", "wb") as fh:
        pickle.dump({"bars": bars, "snaps": snaps, "timeline": HTFTimeline(bars, cfg, daily)}, fh, protocol=4)
    os.replace(out + ".tmp", out)
    return out


def _pair_bars(sym, year, cfg):
    path = f"data/{cfg.pairs.get(sym, '')}_{year}.csv"
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index().between_time("09:30", "15:59")


def add_quant_to_cache(item):
    """Add the statistical inputs to an existing cache file without recomputing the signals."""
    sym, year, _ = item
    path, cfg = f"cache/{sym}_{year}.pkl", Config()
    with open(path, "rb") as fh:
        c = pickle.load(fh)
    df = add_quant(add_indicators(c["bars"], cfg), cfg, _pair_bars(sym, year, cfg))
    q = df[Q_FEATURES].values
    for i, s in enumerate(c["snaps"]):
        if s is not None:
            s.extras.update(dict(zip(Q_FEATURES, (float(v) for v in q[i]))))
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(c, fh, protocol=4)
    os.replace(path + ".tmp", path)
    return path


_CACHE = {}


def run(args):
    """One settings dict on one file -> list of trade records."""
    p, sym, year = args
    key = (sym, year)
    if key not in _CACHE:
        _CACHE.clear()                                   # keep one file in memory per worker
        with open(f"cache/{sym}_{year}.pkl", "rb") as fh:
            _CACHE[key] = pickle.load(fh)
    c = _CACHE[key]
    p = dict(p)
    ov = p.pop("override", None)                      # research: entries from research_edge.py's model
    c["override"] = pd.read_pickle(f"cache_feat/{sym}_{year}.sig.pkl")[ov] if ov else None
    c["pred"] = None
    if p.pop("preds", False):                         # out-of-sample predictions of the combined model
        d = pd.read_pickle(f"cache_feat/{sym}_{year}.pred.pkl")
        c["pred"] = (d["pred"], d["cuts"])
        p.setdefault("entry_mode", "model")
    import number_signal
    number_signal.PRECOMPUTED = None
    if p.get("number_tree_file") and p.get("pressure_trading", True):   # the number for every bar of this file, in one pass
        nkey = ("num", sym, year, p["number_tree_file"])
        if nkey not in _CACHE:
            import joblib
            import fit_number
            f = pd.read_pickle(f"cache_feat/{sym}_{year}.feat.pkl")
            _CACHE[nkey] = dict(zip(f.t, fit_number.tree_number(f, joblib.load(p["number_tree_file"]))))
        number_signal.PRECOMPUTED = _CACHE[nkey]
    trades, _ = run_backtest(c["bars"], make_cfg(p), sym, cache=c)
    return trades, run_backtest.clues


def score(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return dict(trades=0, win_pct=0.0, avg_ret_pct=0.0, pnl=0.0, med_min=0)
    return dict(trades=len(trades), win_pct=round(100 * trades.win.mean(), 1),
                avg_ret_pct=round(trades.ret_pct.mean(), 2), pnl=round(trades.pnl.sum()),
                avg_pnl=round(trades.pnl.mean(), 2), med_min=int(trades.minutes.median()),
                avg_win=round(trades.pnl[trades.pnl > 0].mean(), 1), avg_loss=round(trades.pnl[trades.pnl <= 0].mean(), 1),
                worst=round(trades.pnl.min()), per_contract=round(trades.pnl.sum() / trades.qty.sum(), 2),
                long_share=round(float((trades["mode"] == "runner").mean()), 3) if "mode" in trades else 0.0,
                rsi_share=round(float((trades["setup"] == "rsi_scalp").mean()), 3) if "setup" in trades else 0.0)


def evaluate_settings(settings: list, years, pool) -> pd.DataFrame:
    fl = files(years)
    jobs = [(p, sym, year) for sym, year, _ in fl for p in settings]      # grouped by file: cache stays warm
    res = pool.map(run, jobs, chunksize=len(settings))
    rows = []
    for j, p in enumerate(settings):
        parts = [res[k * len(settings) + j][0] for k in range(len(fl))]
        t = pd.concat(parts, ignore_index=True)
        losing = sum(1 for x in parts if len(x) and x.pnl.sum() < 0)
        rows.append({**score(t), "losing_files": f"{losing}/{len(fl)}", "settings": json.dumps(p)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    stage = sys.argv[1]
    os.makedirs("cache", exist_ok=True)
    with Pool(os.cpu_count()) as pool:
        if stage == "quant":
            for out in pool.imap_unordered(add_quant_to_cache, files()):
                print(out, flush=True)
        elif stage == "cache":
            for out in pool.imap_unordered(build_cache, files()):
                print(out, flush=True)
        elif stage == "search":
            arg = sys.argv[2] if len(sys.argv) > 2 else "60"
            if arg.endswith(".json"):                      # a hand-picked list of settings
                settings = json.load(open(arg))
            else:
                random.seed(11)
                settings = [{}] + [{k: random.choice(v) for k, v in SPACE.items()} for _ in range(int(arg))]
            df = evaluate_settings(settings, TUNE_YEARS, pool)
            df.to_csv(sys.argv[3] if len(sys.argv) > 3 else "search_results.csv", index=False)
            print(df.drop(columns="settings").sort_values("avg_ret_pct", ascending=False).head(25).to_string())
        elif stage in ("validate", "fresh"):
            settings = [json.loads(s) for s in open("candidates.json")]
            df = evaluate_settings(settings, HOLDOUT_YEARS if stage == "validate" else FRESH_YEARS, pool)
            df.to_csv(f"{stage}_results.csv", index=False)
            print(df.to_string())
        elif stage == "final":
            fl = files()
            res = pool.map(run, [({}, sym, year) for sym, year, _ in fl])
            trades = pd.concat([r[0] for r in res], ignore_index=True).sort_values("entry_time")
            clues = pd.concat([r[1] for r in res], ignore_index=True).sort_values("time")
            os.makedirs(journal.BACKTEST_DIR, exist_ok=True)
            trades.to_json(f"{journal.BACKTEST_DIR}/trades.jsonl.gz", orient="records", lines=True, date_format="iso")
            clues.to_json(f"{journal.BACKTEST_DIR}/clues.jsonl.gz", orient="records", lines=True, date_format="iso")
            trades["year"] = pd.to_datetime(trades.entry_time).dt.year
            print(pd.DataFrame({y: score(g) for y, g in trades.groupby("year")}).T.to_string())
            print("ALL", score(trades))
