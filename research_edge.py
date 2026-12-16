"""Do the signals predict where price goes next?

Uses every 1-minute bar in the cache (not just the trades the bot took):
for each bar it records all signal values on 1m/5m/15m and what the
underlying did over the next 30 and 60 minutes. Then it
  1. measures how the bot's own entry signal did, in basis points (1 bp = 0.01%)
  2. trains a model on 2010-2016 to predict the next move and tests it on
     2017-2023, which it never saw.

    python research_edge.py extract     # needs cache/ from optimize.py cache
    python research_edge.py test
"""
import glob
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import direction
from config import Config

HORIZONS = (30, 60)


def extract(path: str) -> str:
    out = path.replace("cache/", "cache_feat/").replace(".pkl", ".feat.pkl")
    if os.path.exists(out):
        return out
    cfg = Config()
    with open(path, "rb") as fh:
        c = pickle.load(fh)
    bars, snaps, tl = c["bars"], c["snaps"], c["timeline"]
    tl.cfg = cfg
    o, cl = bars["open"].values, bars["close"].values
    day = bars.index.normalize().values
    rows = []
    for i, s in enumerate(snaps):
        if s is None or i + 1 >= len(bars):
            continue
        now = bars.index[i] + pd.Timedelta(minutes=1)
        htf = tl.at(now)
        if htf is None:
            continue
        r = {"t": bars.index[i], **direction.bar_features(s, htf, now)}
        for h in HORIZONS:                       # enter at the next bar's open, leave h minutes later, same day only
            j = i + h
            r[f"fwd{h}"] = 1e4 * (cl[j] / o[i + 1] - 1) if j < len(bars) and day[j] == day[i] else np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    df["sym"] = os.path.basename(path).split("_")[0]
    df.to_pickle(out)
    return out


def test() -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor
    df = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob("cache_feat/*.feat.pkl"))], ignore_index=True)
    df["year"] = df.t.dt.year
    cfg = Config()
    feats = [c for c in df.columns if c not in ("t", "year", "sym") and not c.startswith("fwd")]
    train, test_ = df[df.year <= 2016], df[df.year >= 2017]
    print(f"bars: {len(df):,}  (train 2010-2016: {len(train):,}, test 2017-2023: {len(test_):,})")
    print(f"typical 60-minute move: {test_.fwd60.abs().median():.1f} bp")

    print("\n1) The bot's own entry signal (score beyond +/-%.2f with 5m/15m agreeing), test years" % cfg.entry_threshold)
    for h in HORIZONS:
        for name, d in (("bullish", 1), ("bearish", -1)):
            m = (test_.score_1m * d >= cfg.entry_threshold) & (test_.htf * d >= cfg.htf_min_score) & (test_.minute <= 150)
            x = (test_.loc[m, f"fwd{h}"] * d).dropna()
            print(f"   {name:8s} next {h} min: {x.mean():+.2f} bp average in the signal's direction "
                  f"({len(x):,} bars, {100 * (x > 0).mean():.1f}% right)")

    print("\n2) Each signal alone: correlation with the next 60-minute move (test years; 0 = no information)")
    ic = {c: test_[c].corr(test_.fwd60, method="spearman") for c in feats if c.endswith(("_1m", "_5m", "_15m"))}
    s = pd.Series(ic).sort_values()
    print("   most negative:", ", ".join(f"{k} {v:+.3f}" for k, v in s.head(4).items()))
    print("   most positive:", ", ".join(f"{k} {v:+.3f}" for k, v in s.tail(4).items()))

    print("\n3) Model trained on 2010-2016 to predict the next move, tested on 2017-2023")
    for h in HORIZONS:
        tr = train.dropna(subset=[f"fwd{h}"]).iloc[::3]              # thin overlapping samples
        te = test_.dropna(subset=[f"fwd{h}"])
        y = (tr[f"fwd{h}"] / tr.atr_bp).clip(-15, 15)                # volatility-normalised target
        model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=500,
                                              l2_regularization=5.0, random_state=0).fit(tr[feats], y)
        pred = model.predict(te[feats])
        print(f"   next {h} min: correlation of prediction with outcome {pd.Series(pred).corr(te[f'fwd{h}'].reset_index(drop=True), method='spearman'):+.3f}")
        for q in (0.10, 0.02):
            hi, lo = np.quantile(pred, 1 - q), np.quantile(pred, q)
            long_, short_ = te.loc[pred >= hi, f"fwd{h}"], -te.loc[pred <= lo, f"fwd{h}"]
            both = pd.concat([long_, short_])
            print(f"      model's most confident {int(200 * q)}% of bars: {both.mean():+.2f} bp average in its direction "
                  f"({100 * (both > 0).mean():.1f}% right; longs {long_.mean():+.2f}, shorts {short_.mean():+.2f})")
    print("\nFor scale: a 0.45-delta option held about an hour needs roughly +6 to +10 bp in its favour just to "
          "cover time decay, spread and commission.")


def make_signals() -> None:
    """Train the 60-minute model on 2010-2016 and save its buy/sell calls for
    2017-2023 so the backtester can trade them (optimize.py, "override")."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    df = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob("cache_feat/*.feat.pkl"))], ignore_index=True)
    df["year"] = df.t.dt.year
    feats = [c for c in df.columns if c not in ("t", "year", "sym") and not c.startswith("fwd")]
    tr = df[df.year <= 2016].dropna(subset=["fwd60"]).iloc[::3]
    model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=500,
                                          l2_regularization=5.0, random_state=0)
    model.fit(tr[feats], (tr.fwd60 / tr.atr_bp).clip(-15, 15))
    ptr = model.predict(tr[feats])
    cuts = {q: (np.quantile(ptr, 1 - q), np.quantile(ptr, q)) for q in (0.02, 0.05)}   # thresholds from training data only
    te = df[df.year >= 2017].copy()
    te["pred"] = model.predict(te[feats])
    for (sym, year), g in te.groupby(["sym", "year"]):
        out = {}
        for q, (hi, lo) in cuts.items():
            d = pd.Series(np.where(g.pred >= hi, 1, np.where(g.pred <= lo, -1, 0)), index=g.t.values)
            out[f"both{int(q * 100)}"] = d[d != 0]
            out[f"long{int(q * 100)}"] = d[d == 1]
        pd.to_pickle(out, f"cache_feat/{sym}_{year}.sig.pkl")
        print(sym, year, {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        os.makedirs("cache_feat", exist_ok=True)
        with Pool(os.cpu_count()) as pool:
            for out in pool.imap_unordered(extract, sorted(glob.glob("cache/*.pkl"))):
                print(out, flush=True)
    elif sys.argv[1] == "signals":
        make_signals()
    else:
        test()
