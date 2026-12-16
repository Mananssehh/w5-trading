"""Fit the trade number's weights on the STOCK's own price history (no options).

    python fit_number.py            # fit on 2010-2016, check on 2017-2023, then save number_model.json

For every 1-minute bar in the history it knows every signal on every
timeframe and what the stock did over the next 30 minutes. It finds the
weights that best turn the signals into that next move.

Signals that measure "how far from normal" (RSI, position inside the
Bollinger bands, distance from VWAP, momentum, how stretched price is against
its own recent range...) are cut into bands, each with its own weight, so an
extreme reading (RSI 90) can count for far more than a mild one (RSI 62)
if the history says it should.

Needs cache_feat/*.feat.pkl (research_edge.py extract).
"""
import glob
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from adaptive import SIGNALS

TFS = ("1m", "5m", "15m", "390m")
RSI_EDGES = [10, 15, 20, 25, 30, 40, 60, 70, 75, 80, 85, 90]
QUANTS = [0.01, 0.05, 0.20, 0.80, 0.95, 0.99]           # bands for the other "how far from normal" readings
BANDED = (["x_rsi", "x_rsi_5m", "x_rsi_15m", "x_rsi_390m", "x_pctb", "x_pctb_5m", "x_pctb_15m", "x_pctb_390m",
           "x_vwap_dist_atr", "x_mom", "x_vol_trend", "x_vol_ratio", "x_q_ret5", "x_q_ret15", "x_q_ret60", "x_q_z60", "x_q_z240",
           "x_q_from_open", "x_q_gap", "x_q_or_pos", "x_q_rel15", "x_q_rel60"])
LINEAR = [f"{s}_{tf}" for tf in TFS for s in SIGNALS]
HORIZON = 30
OUT = "number_model.json"


def load() -> pd.DataFrame:
    df = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob("cache_feat/*.feat.pkl"))], ignore_index=True)
    df["year"] = df.t.dt.year
    df["y"] = (df[f"fwd{HORIZON}"] / (df.atr_bp * np.sqrt(HORIZON))).clip(-5, 5)      # next move, in typical moves
    return df.dropna(subset=["y"]).reset_index(drop=True)


def edges_for(df: pd.DataFrame) -> dict:
    return {c: (RSI_EDGES if "rsi" in c else sorted(set(np.round(df[c].quantile(QUANTS).values, 4)))) for c in BANDED}


def design(df: pd.DataFrame, edges: dict):
    """One column per linear signal, one per band of each banded reading (the middle band is the baseline)."""
    cols, names = [df[c].fillna(0.0).values.astype(np.float32) for c in LINEAR], list(LINEAR)
    for c in BANDED:
        e = edges[c]
        b = np.searchsorted(e, df[c].fillna(np.nan).values, side="right")
        b[df[c].isna().values] = len(e) // 2
        for k in range(len(e) + 1):
            if k == len(e) // 2:
                continue
            cols.append((b == k).astype(np.float32))
            names.append(f"{c}|{k}")
    return np.column_stack(cols), names


def fit(df: pd.DataFrame, edges: dict):
    X, names = design(df, edges)
    m = Ridge(alpha=10000.0).fit(X, df.y.values)
    pred = X @ m.coef_
    return dict(zip(names, (float(v) for v in m.coef_))), float(np.mean(pred)), float(np.quantile(np.abs(pred - np.mean(pred)), 0.99))


def number(df: pd.DataFrame, model: dict) -> np.ndarray:
    X, names = design(df, model["edges"])
    w = np.array([model["weights"][n] for n in names], dtype=np.float32)
    return np.clip(100 * (X @ w - model["center"]) / model["scale"], -100, 100)


GBM = dict(max_iter=400, learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=5000, l2_regularization=20.0, random_state=0)


def raw_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in ("t", "year", "sym", "y") and not c.startswith("fwd")]


def fit_tree(df: pd.DataFrame) -> dict:
    """The stronger version of the number: a boosted-tree model of whether the
    stock is higher 30 minutes later. Unlike fixed weights it can use
    combinations (the same RSI means different things in different trends)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    cols = raw_columns(df)
    m = HistGradientBoostingClassifier(**GBM).fit(df[cols].values.astype(float), (df[f"fwd{HORIZON}"] > 0).astype(int).values)
    p = m.predict_proba(df[cols].values.astype(float))[:, 1]
    center = float(np.median(p))
    return {"model": m, "columns": cols, "center": center, "scale": float(np.quantile(np.abs(p - center), 0.99))}


def tree_number(df: pd.DataFrame, t: dict) -> np.ndarray:
    p = t["model"].predict_proba(df[t["columns"]].values.astype(float))[:, 1]
    return np.clip(100 * (p - t["center"]) / t["scale"], -100, 100)


def table(df: pd.DataFrame, n: np.ndarray, title: str) -> None:
    f = df[f"fwd{HORIZON}"].values
    print(f"\n{title}: {len(df):,} bars. Stock was higher {HORIZON} min later {100 * (f[f != 0] > 0).mean():.1f}% of the time overall.")
    print(f"  {'number':>14} {'share of bars':>14} {'avg next move (bp)':>19} {'went the number’s way':>22}")
    for lo, hi in ((-100, -60), (-60, -40), (-40, -25), (-25, -10), (-10, 10), (10, 25), (25, 40), (40, 60), (60, 100.01)):
        g = f[(n >= lo) & (n < hi)]
        if len(g) < 200:
            continue
        g0 = g[g != 0]
        way = "" if lo < 0 < hi else f"{100 * ((g0 > 0) if lo > 0 else (g0 < 0)).mean():.1f}%"
        print(f"  {lo:>6.0f} to {min(hi, 100):>4.0f} {100 * len(g) / len(f):>13.1f}% {g.mean():>19.2f} {way:>22}")


def band_label(c: str, k: int, e: list) -> str:
    return f"below {e[0]:g}" if k == 0 else f"above {e[-1]:g}" if k == len(e) else f"{e[k - 1]:g} to {e[k]:g}"


def report(df: pd.DataFrame, model: dict, title: str) -> None:
    n = number(df, model)
    print(f"\n{title}: {len(df):,} bars. Link between the number and the next {HORIZON} min move: correlation {np.corrcoef(n, df.y)[0, 1]:+.3f}")
    print(f"  {'number':>14} {'share of bars':>14} {'avg next move (bp)':>19} {'went the number’s way':>22}")
    for lo, hi in ((-100, -60), (-60, -40), (-40, -25), (-25, -10), (-10, 10), (10, 25), (25, 40), (40, 60), (60, 100.01)):
        g = df[(n >= lo) & (n < hi)]
        if len(g) < 200:
            continue
        side = -1 if hi <= 0 else 1
        way = "" if lo < 0 < hi else f"{100 * (np.sign(g[f'fwd{HORIZON}']) == side).mean():.1f}%"
        print(f"  {lo:>6.0f} to {min(hi, 100):>4.0f} {100 * len(g) / len(df):>13.1f}% {g[f'fwd{HORIZON}'].mean():>19.2f} {way:>22}")


if __name__ == "__main__":
    df = load()
    train, test = df[df.year <= 2016], df[df.year >= 2017]
    edges = edges_for(train)
    w, center, scale = fit(train, edges)
    model = {"weights": w, "edges": edges, "center": center, "scale": scale, "horizon": HORIZON}
    report(train, model, "Fitted on 2010-2016")
    report(test, model, "Checked on 2017-2023 (never used for fitting)")

    print("\nWhat RSI on the 5-minute chart was followed by (2017-2023, plain averages, no model):")
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 70), (70, 80), (80, 90), (90, 101)):
        g = test[(test.x_rsi_5m >= lo) & (test.x_rsi_5m < hi)]
        if len(g):
            print(f"  RSI {lo:>3}-{min(hi, 100):<3} {len(g):>8,} bars   next 30 min: {g.fwd30.mean():+6.2f} bp on average, up {100 * (g.fwd30 > 0).mean():.0f}% of the time")

    print("\nBiggest weights (move the number most; + = bullish):")
    top = sorted(w.items(), key=lambda kv: -abs(kv[1]))[:25]
    for name, v in top:
        c, _, k = name.partition("|")
        print(f"  {100 * v / scale:+7.1f}  {c}" + (f"  [{band_label(c, int(k), edges[c])}]" if k else "  (per full signal)"))

    import joblib
    t16 = fit_tree(train)
    table(train, tree_number(train, t16), "TREE MODEL fitted on 2010-2016")
    table(test, tree_number(test, t16), "TREE MODEL checked on 2017-2023 (never used for fitting)")
    for y in sorted(test.year.unique()):
        d = test[test.year == y]
        n, f = tree_number(d, t16), d[f"fwd{HORIZON}"].values
        up, dn = f[(n >= 40) & (f != 0)], f[(n <= -40) & (f != 0)]
        print(f"  {y}: number >= +40 right {100 * (up > 0).mean():.1f}% of {len(up):,}; <= -40 right {100 * (dn < 0).mean():.1f}% of {len(dn):,}")
    if "--no-save" not in sys.argv:
        joblib.dump(t16, "number_tree_2016.joblib")
        joblib.dump(fit_tree(df), "number_tree.joblib")

        edges = edges_for(df)                                   # final version: all years
        w, center, scale = fit(df, edges)
        with open(OUT, "w") as f:
            json.dump({"weights": w, "edges": edges, "center": center, "scale": scale, "horizon": HORIZON,
                       "fitted_on": f"{int(df.year.min())}-{int(df.year.max())}, {len(df):,} bars"}, f, indent=1)
        with open("number_model_2016.json", "w") as f:           # the version the 2017+ tests must use
            json.dump(model, f, indent=1)
        print(f"\nsaved {OUT} (all years) and number_model_2016.json (2010-2016 only, for honest testing)")
