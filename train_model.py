"""Learn from the trade journal: which variables go with wins and profit.

    python train_model.py                              # live journal (journal/trades.jsonl)
    python train_model.py journal_backtest/trades.jsonl
    python train_model.py journal/trades.jsonl journal_backtest/trades.jsonl

Prints
  1. win rate and average return for each variable, split by whether it
     supported the trade, was neutral, or was against it
  2. the same for each named alert (pattern) present vs absent
  3. a model that predicts win probability and expected % return per trade,
     scored on the most recent 30% of trades it never saw during training
  4. which variables the model relies on most

Saves the model to model.joblib. Signal values in the journal are
direction-aligned: positive = supported the trade.
"""
import re
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, roc_auc_score

OUTCOME = {"entry_time", "exit_time", "underlying", "contract", "strike", "qty", "entry", "exit", "pnl",
           "ret_pct", "win", "minutes", "best_pct", "worst_pct", "reason", "reason_type", "alerts",
           "symbol", "right", "entry_vs_mid_pct", "exit_spread_pct", "exit_vs_mid_pct",
           "final_exit", "partials", "mode", "setup", "mode0"}
MIN_FOR_MODEL = 200


def load(paths) -> pd.DataFrame:
    frames = [pd.read_csv(p) if p.endswith(".csv") else pd.read_json(p, lines=True) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    return df.sort_values("entry_time").reset_index(drop=True)


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[[c for c in df.columns if c not in OUTCOME]].apply(pd.to_numeric, errors="coerce")
    X["is_call"] = (df["right"] == "CALL").astype(int)
    for sym in sorted(df["symbol"].dropna().unique()):
        X[f"sym_{sym}"] = (df["symbol"] == sym).astype(int)
    flags = df["alerts"].fillna("").str.get_dummies(sep="|")
    flags = flags.loc[:, flags.sum() >= 5].add_prefix("alert: ")      # ignore patterns seen < 5 times
    return pd.concat([X, flags], axis=1)


def variable_tables(df: pd.DataFrame, X: pd.DataFrame) -> None:
    base_win, base_ret = 100 * df.win.mean(), df.ret_pct.mean()
    print(f"\nAll trades: {len(df)}   win rate {base_win:.1f}%   avg return {base_ret:+.1f}%   "
          f"avg P&L {df.pnl.mean():+.0f}")

    if "exit_vs_mid_pct" in df.columns and df["exit_vs_mid_pct"].notna().any():
        print(f"Real trading costs so far: paid {df['entry_vs_mid_pct'].mean():+.2f}% vs mid on entry, "
              f"{df['exit_vs_mid_pct'].mean():+.2f}% on exit; average quoted spread at exit {df['exit_spread_pct'].mean():.2f}%. "
              "The backtest assumes 1% per fill (slippage_pct in config.py).")

    rows = []
    signal_cols = [c for c in X.columns if (re.search(r"_\d+m$", c) or c == "htf_blend")
                   and not c.startswith(("agree_", "alert"))]
    for c in signal_cols:
        for label, mask in (("supports", X[c] > 0.2), ("neutral", X[c].between(-0.2, 0.2)), ("against", X[c] < -0.2)):
            if mask.sum() >= 10:
                rows.append((c, label, int(mask.sum()), 100 * df.win[mask].mean(), df.ret_pct[mask].mean()))
    t = pd.DataFrame(rows, columns=["variable", "state", "trades", "win_%", "avg_ret_%"])
    print("\n1) Signals: results by whether the signal supported the trade (10+ trades per row)")
    print(t.round(1).to_string(index=False) if len(t) else "   not enough trades yet")

    rows = []
    for c in [c for c in X.columns if c.startswith("alert: ")]:
        on = X[c] == 1
        rows.append((c[7:], int(on.sum()), 100 * df.win[on].mean(), df.ret_pct[on].mean(),
                     100 * df.win[~on].mean(), df.ret_pct[~on].mean()))
    t = pd.DataFrame(rows, columns=["alert", "trades", "win_%", "avg_ret_%", "win_%_without", "avg_ret_%_without"])
    print("\n2) Alerts: results when each pattern was showing at entry (calls and puts combined)")
    print(t.sort_values("avg_ret_%", ascending=False).round(1).to_string(index=False) if len(t) else "   none yet")

    df = df.assign(hour=df.entry_time.dt.hour)
    print("\n   By hour of entry / by side / by symbol")
    for key in ("hour", "right", "symbol"):
        print(df.groupby(key).agg(trades=("win", "size"), win_pct=("win", lambda s: 100 * s.mean()),
                                  avg_ret_pct=("ret_pct", "mean")).round(1).to_string())


def train(df: pd.DataFrame, X: pd.DataFrame) -> None:
    n = len(df)
    if n < MIN_FOR_MODEL:
        print(f"\n3) Model skipped: {n} trades so far, need {MIN_FOR_MODEL}+ for anything meaningful. "
              "The tables above are small-sample too; treat them as hints.")
        return
    cut = int(n * 0.7)                       # oldest 70% train, newest 30% test (no peeking ahead)
    Xtr, Xte = X.iloc[:cut], X.iloc[cut:]
    ytr, yte = df.win.iloc[:cut], df.win.iloc[cut:]
    rtr, rte = df.ret_pct.iloc[:cut], df.ret_pct.iloc[cut:]
    params = dict(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=20, l2_regularization=1.0,
                  random_state=0)
    clf = HistGradientBoostingClassifier(**params).fit(Xtr, ytr)
    reg = HistGradientBoostingRegressor(**params).fit(Xtr, rtr)

    p = clf.predict_proba(Xte)[:, 1]
    e = reg.predict(Xte)
    print(f"\n3) Model check on the newest {len(yte)} trades (not used for training)")
    if yte.nunique() == 2:
        print(f"   Win prediction AUC   {roc_auc_score(yte, p):.2f}   (0.50 = coin flip, above ~0.55 is useful)")
    print(f"   Return error (MAE)   {mean_absolute_error(rte, e):.1f} pts   "
          f"vs {mean_absolute_error(rte, np.full(len(rte), rtr.mean())):.1f} for always guessing the average")
    te = df.iloc[cut:].assign(p=p, e=e)
    te["confidence"] = pd.qcut(te.p.rank(method="first"), 3, labels=["low", "middle", "high"])
    print("   Did trades the model liked actually do better?")
    print(te.groupby("confidence", observed=True).agg(
        trades=("win", "size"), predicted_win_pct=("p", lambda s: 100 * s.mean()),
        actual_win_pct=("win", lambda s: 100 * s.mean()), predicted_ret_pct=("e", "mean"),
        actual_ret_pct=("ret_pct", "mean"), total_pnl=("pnl", "sum")).round(1).to_string())

    imp = permutation_importance(clf, Xte, yte, n_repeats=10, random_state=0, scoring="neg_log_loss")
    top = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).head(12)
    print("\n4) Variables the win model leans on most (higher = matters more; near 0 or negative = noise)")
    print(top.round(4).to_string())

    joblib.dump({"win_model": clf, "return_model": reg, "columns": list(X.columns), "trained_on": n,
                 "trained_at": str(pd.Timestamp.now())}, "model.joblib")
    print("\nSaved model.joblib")


if __name__ == "__main__":
    paths = sys.argv[1:] or ["journal/trades.jsonl"]
    data = load(paths)
    feats = feature_matrix(data)
    variable_tables(data, feats)
    train(data, feats)
