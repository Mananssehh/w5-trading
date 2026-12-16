"""Walk-forward evaluation of the current config on 2017-2023.

  variant "oos": direction model + trade-number tree trained on 2010-2016 only
  variant "ins": the shipped models (trained on all years, so 2017-2023 is in-sample)

Each (symbol, year) is run as its own $25,000 account with the bot's real sizing,
and also with fixed 1 contract (research mode, daily loss limit off).
    python wf_eval.py oos|ins [slippage]
"""
import glob
import os
import pickle
import sys
from multiprocessing import Pool

import joblib
import pandas as pd

import fit_number
import number_signal
from backtest import run_backtest
from config import Config

YEARS = tuple(int(y) for y in os.environ.get("YEARS", "2017,2018,2019,2020,2023").split(","))
VARIANT = sys.argv[1]
SLIP = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
EDGE = float(sys.argv[3]) if len(sys.argv) > 3 else None
DIR = os.environ.get("DIRM") or {"oos": "wf_models/B.joblib", "ins": "direction_shipped.joblib"}[VARIANT]
TREE = os.environ.get("TREEM") or {"oos": "number_tree_2016.joblib", "ins": "number_tree_shipped.joblib"}[VARIANT]


def one(args):
    sym, year, mode = args
    with open(f"cache/{sym}_{year}.pkl", "rb") as fh:
        c = pickle.load(fh)
    f = pd.read_pickle(f"cache_feat/{sym}_{year}.feat.pkl")
    d = joblib.load(DIR)
    pred = pd.Series(d["model"].predict(f[d["columns"]].values.astype(float)), index=pd.DatetimeIndex(f.t.values))
    c["pred"], c["override"] = (pred, d["cuts"]), None
    number_signal.PRECOMPUTED = dict(zip(f.t, fit_number.tree_number(f, joblib.load(TREE))))
    cfg = Config()
    cfg.number_tree_file = TREE
    if SLIP is not None:
        cfg.slippage_pct = SLIP
    if EDGE is not None:
        cfg.min_edge_ratio = EDGE
    if mode == "fixed1":
        cfg.fixed_contracts = 1
        cfg.daily_loss_limit_pct = 1.0
    trades, curve = run_backtest(c["bars"], cfg, sym, cache=c)
    trades = trades.assign(year=year, mode_run=mode)
    return sym, year, mode, trades, curve


if __name__ == "__main__":
    jobs = [(s, y, m) for s in ("SPY", "QQQ") for y in YEARS for m in ("account", "fixed1")]
    with Pool(os.cpu_count()) as pool:
        res = pool.map(one, jobs, chunksize=1)
    tag = VARIANT + (f"_slip{SLIP}" if SLIP is not None else "") + (f"_edge{EDGE}" if EDGE is not None else "")
    os.makedirs("wf_out", exist_ok=True)
    pd.to_pickle(res, f"wf_out/{tag}.pkl")
    rows = []
    for sym, year, mode, t, curve in res:
        dd = float((curve / curve.cummax() - 1).min()) if len(curve) else 0.0
        rows.append(dict(sym=sym, year=year, mode=mode, trades=len(t),
                         win=round(100 * t.win.mean(), 1) if len(t) else 0,
                         avg_ret=round(t.ret_pct.mean(), 2) if len(t) else 0,
                         pnl=round(t.pnl.sum()) if len(t) else 0,
                         ret_pct=round(100 * (curve.iloc[-1] / 25000 - 1), 1) if len(curve) else 0,
                         maxdd=round(100 * dd, 1)))
    print(pd.DataFrame(rows).to_string(index=False))
