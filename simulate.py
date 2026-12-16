"""Runs the backtester over every file in data/ (in parallel) and collects
all trades and exit-warning records into journal_backtest/ for
train_model.py and adaptive.py.

    python get_data.py          # download the price history first
    python simulate.py          # default weights, every file

Research settings, so every signal gets a clean, comparable result:
  * always 1 contract, and the daily loss limit is off (a losing streak must
    not shrink or stop the sample)
  * each file's prices are rescaled to an assumed present-day level (--levels),
    so premiums, strike spacing and the $0.65 commission bite the way they
    would now rather than as they did when SPY was $110. Signals are unaffected.
    python simulate.py --weights learned_weights.json --tag learned --years 2018 2023
"""
import argparse
import glob
import os
import re
import time
from multiprocessing import Pool

import pandas as pd

import adaptive
import journal
from backtest import run_backtest
from config import Config

ARGS = None


def one(path: str):
    sym, year = re.match(r"(\w+?)_(\d{4})\.csv", os.path.basename(path)).groups()
    out = f"{journal.BACKTEST_DIR}/parts/{ARGS['tag']}_{sym}_{year}"
    if os.path.exists(out + "_trades.jsonl.gz"):
        return path, None
    cfg = Config()
    cfg.fixed_contracts = 1
    if ARGS["weights"]:
        adaptive.load(cfg, ARGS["weights"])
    bars = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    k = ARGS["levels"].get(sym, 0) / bars["close"].median() if ARGS["levels"].get(sym) else 1.0
    bars[["open", "high", "low", "close"]] *= k
    t0 = time.time()
    trades, curve = run_backtest(bars, cfg, sym)
    trades.to_json(out + "_trades.jsonl.gz", orient="records", lines=True)
    run_backtest.clues.to_json(out + "_clues.jsonl.gz", orient="records", lines=True)
    return path, (len(trades), round(trades.pnl.sum()) if len(trades) else 0, round(time.time() - t0))


def collect(tag: str) -> pd.DataFrame:
    for kind in ("trades", "clues"):
        parts = sorted(glob.glob(f"{journal.BACKTEST_DIR}/parts/{tag}_*_{kind}.jsonl.gz"))
        df = pd.concat([pd.read_json(p, lines=True) for p in parts], ignore_index=True)
        df = df.sort_values("entry_time" if kind == "trades" else "time")
        name = kind if tag == "default" else f"{kind}_{tag}"
        df.to_json(f"{journal.BACKTEST_DIR}/{name}.jsonl.gz", orient="records", lines=True, date_format="iso")
        if kind == "trades":
            trades = df
    return trades


def summary(trades: pd.DataFrame) -> pd.DataFrame:
    t = trades.assign(year=pd.to_datetime(trades.entry_time).dt.year)
    g = t.groupby(["symbol", "year"]).agg(trades=("win", "size"), win_pct=("win", lambda s: 100 * s.mean()),
                                         avg_ret_pct=("ret_pct", "mean"), pnl=("pnl", "sum"))
    return g.round(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="learned weights file to test (default: built-in weights)")
    ap.add_argument("--tag", default="default", help="name for this batch of runs")
    ap.add_argument("--years", nargs=2, type=int, default=[0, 9999])
    ap.add_argument("--levels", nargs="*", default=["SPY=650", "QQQ=600"], help="assumed current prices")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    ARGS = {"weights": a.weights, "tag": a.tag,
            "levels": {s.split("=")[0]: float(s.split("=")[1]) for s in a.levels}}
    os.makedirs(f"{journal.BACKTEST_DIR}/parts", exist_ok=True)
    files = [f for f in sorted(glob.glob("data/*_*.csv"))
             if a.years[0] <= int(re.search(r"_(\d{4})\.csv", f).group(1)) <= a.years[1]]
    with Pool(a.workers) as pool:
        for path, res in pool.imap_unordered(one, files):
            print(path, "already done" if res is None else "trades=%d pnl=%+d (%ds)" % res, flush=True)
    all_trades = collect(a.tag)
    print(f"\n{len(all_trades):,} simulated trades")
    print(summary(all_trades).to_string())
