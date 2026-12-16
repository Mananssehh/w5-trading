"""Honest testing of the entry model: it only ever trades years it was not trained on.

    python walkforward.py preds                       # A: trained 2010-2014, predicts 2015-2016 (for choosing settings)
                                                      # B: trained 2010-2016, predicts 2017-2023 (final check only)
    python walkforward.py run grid.json 2015,2016 out.csv   # backtest a list of settings on those years
    python walkforward.py account 2017,2018,2019 25000      # a $25,000 account with real position sizing

Needs cache/ (optimize.py cache) and cache_feat/ (research_edge.py extract).
"""
import glob
import json
import os
import pickle
import sys
from multiprocessing import Pool

import joblib
import pandas as pd

import direction
import optimize
from backtest import run_backtest
from config import Config


def make_preds() -> None:
    os.makedirs("wf_models", exist_ok=True)
    direction.train(2014, "wf_models/A.joblib")
    direction.train(2016, "wf_models/B.joblib")
    df = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob("cache_feat/*.feat.pkl"))], ignore_index=True)
    for path, lo, hi in (("wf_models/A.joblib", 2015, 2016), ("wf_models/B.joblib", 2017, 2023)):
        d = joblib.load(path)
        te = df[(df.t.dt.year >= lo) & (df.t.dt.year <= hi)].copy()
        te["pred"] = d["model"].predict(te[d["columns"]].values.astype(float))
        for (sym, year), g in te.groupby(["sym", te.t.dt.year]):
            pd.to_pickle({"pred": pd.Series(g.pred.values, index=pd.DatetimeIndex(g.t.values)), "cuts": d["cuts"]},
                         f"cache_feat/{sym}_{year}.pred.pkl")
            print(sym, year, len(g), flush=True)


def run(grid: str, years: set, out: str) -> pd.DataFrame:
    settings = json.load(open(grid))
    with Pool(os.cpu_count()) as pool:
        df = optimize.evaluate_settings(settings, years, pool)
    days = sum(pd.read_pickle(f"cache_feat/{s}_{y}.pred.pkl")["pred"].index.normalize().nunique()
               for s, y, _ in optimize.files(years))
    df["per_day"] = (df.trades / days).round(1)                 # trades per symbol per day
    df.to_csv(out, index=False)
    return df


def _account_one(args):
    sym, year, equity = args
    with open(f"cache/{sym}_{year}.pkl", "rb") as fh:
        c = pickle.load(fh)
    d = pd.read_pickle(f"cache_feat/{sym}_{year}.pred.pkl")
    c["pred"], c["override"] = (d["pred"], d["cuts"]), None
    cfg = Config()
    cfg.start_equity = equity
    trades, curve = run_backtest(c["bars"], cfg, sym, cache=c)
    dd = float((curve / curve.cummax() - 1).min())
    return dict(symbol=sym, year=year, trades=len(trades), end_equity=round(float(curve.iloc[-1])),
                return_pct=round(100 * (float(curve.iloc[-1]) / equity - 1), 1), max_drawdown_pct=round(100 * dd, 1),
                contracts_per_trade=round(float(trades.qty.mean()), 1) if len(trades) else 0.0)


def account(years: set, equity: float) -> pd.DataFrame:
    """What an account of `equity` dollars would have done trading ONE symbol
    for each year, with the bot's real position sizing and daily loss limit."""
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(_account_one, [(s, y, equity) for s, y, _ in optimize.files(years)])
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if sys.argv[1] == "preds":
        make_preds()
    elif sys.argv[1] == "account":
        print(account({int(y) for y in sys.argv[2].split(",")}, float(sys.argv[3]) if len(sys.argv) > 3 else 25000.0).to_string(index=False))
    else:
        run(sys.argv[2], {int(y) for y in sys.argv[3].split(",")}, sys.argv[4])
