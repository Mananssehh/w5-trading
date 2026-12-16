"""Step 3: do the signals predict direction better than simple baselines?

Train on 2010-2016 only, test on later years. Every rule picks its most extreme
10% of bars each way (cut-offs set on the TRAINING years) and goes long or short
the underlying for the next 60 minutes. Results in basis points of the stock's move.

    python edge_test.py [test_years e.g. 2017,2018,2019,2020,2023] [horizon 60]
"""
import glob
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

import fit_number

H = int(sys.argv[2]) if len(sys.argv) > 2 else 60
Y = f"fwd{H}"
TEST = {int(y) for y in sys.argv[1].split(",")} if len(sys.argv) > 1 else None
Q = 0.10

df = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob("cache_feat/*.feat.pkl"))], ignore_index=True)
df["year"] = df.t.dt.year
df["day"] = df.t.dt.normalize()
df = df.dropna(subset=[Y])
df = df[df.minute <= 390 - H]
TE = int(os.environ.get("TRAIN_END", "2016"))
train = df[df.year <= TE]
test = df[df.year.isin(TEST)] if TEST else df[df.year > TE]
feats = [c for c in df.columns if c not in ("t", "year", "sym", "day") and not c.startswith("fwd")]
SMALL = ["x_q_ret15", "x_q_ret60", "x_q_z60", "x_q_z240", "x_q_from_open", "x_q_gap", "x_vwap_dist_atr",
         "x_rsi_5m", "x_rsi_15m", "trend_15m", "trend_390m", "x_q_volreg", "minute"]

tr = train.iloc[::3]
ytr = (tr[Y] / tr.atr_bp).clip(-15, 15)


def hgb(cols):
    m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=500,
                                      l2_regularization=5.0, random_state=0).fit(tr[cols].values, ytr)
    return lambda d: m.predict(d[cols].values)


def ridge(cols):
    mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
    m = Ridge(alpha=10.0).fit(((tr[cols] - mu) / sd).fillna(0).values, ytr)
    return lambda d: m.predict(((d[cols] - mu) / sd).fillna(0).values)


tree16 = joblib.load(os.environ.get("TREEM", "number_tree_2016.joblib"))
B = joblib.load(os.environ.get("DIRM", "wf_models/B.joblib"))
rng = np.random.default_rng(0)
RULES = {
    "Bot's entry model (all inputs, trained to %d)" % TE: lambda d: B["model"].predict(d[B["columns"]].values.astype(float)),
    "Bot's trade number (trained to %d)" % TE: lambda d: fit_number.tree_number(d, tree16),
    "Small model, 13 inputs": hgb(SMALL),
    "Simple linear model, all inputs": ridge(feats),
    "Baseline: momentum (last 60 min)": lambda d: d.x_q_ret60.values,
    "Baseline: mean reversion (stretch)": lambda d: -d.x_q_z60.values,
    "Baseline: coin flip": lambda d: rng.standard_normal(len(d)),
}

drift = test[Y].mean()
print(f"Test years {sorted(test.year.unique())}, {len(test):,} bars, next {H} min. "
      f"Always-long baseline: {drift:+.2f} bp per trade, up {100 * (test[Y] > 0).mean():.1f}% of the time.\n")
print(f"{'rule':50s} {'long bp':>8s} {'short bp':>8s} {'both bp':>8s} {'right%':>7s} {'t(daily)':>8s}  per-year both bp")
rows = []
for name, f in RULES.items():
    ptr, pte = f(tr), f(test)
    hi, lo = np.quantile(ptr, 1 - Q), np.quantile(ptr, Q)
    side = np.where(pte >= hi, 1, np.where(pte <= lo, -1, 0))
    g = test.assign(side=side, r=side * test[Y].values)
    g = g[g.side != 0]
    lng, sht = g[g.side == 1].r, g[g.side == -1].r
    daily = g.groupby("day").r.mean()
    t = daily.mean() / daily.std() * np.sqrt(len(daily))
    yr = g.groupby("year").r.mean()
    print(f"{name:50s} {lng.mean():+8.2f} {sht.mean():+8.2f} {g.r.mean():+8.2f} {100 * (g.r > 0).mean():6.1f}% {t:+8.1f}  "
          + " ".join(f"{y}:{v:+.1f}" for y, v in yr.items()))
    rows.append(dict(rule=name, long_bp=lng.mean(), short_bp=sht.mean(), both_bp=g.r.mean(), right=(g.r > 0).mean(), t=t,
                     share=len(g) / len(test)))

pd.DataFrame(rows).to_csv(f"edge_test_h{H}_te{TE}.csv", index=False)
print("\nHurdles (one round trip, in bp of the stock's price): shares ~1-2 bp; "
      "a 1-5 day ATM option held ~1 hour needs roughly 6-10 bp just to cover spread, slippage and time decay.")
