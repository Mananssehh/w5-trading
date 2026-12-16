import math, sys, numpy as np, pandas as pd
import strats
from strats import GRIDS, B

import os
SIDE_BP = float(os.environ.get('SIDE_BP', 1.0))         # shares: 1 bp per side (spread + slippage), so 2 bp round trip
EXAM = (2024, 2025, 2026)


def all_trades():
    out = []
    for name, (fn, grid) in GRIDS.items():
        for p in grid:
            for sym in ("SPY", "QQQ"):
                t = fn(sym, *p)
                t["strat"] = name
                out.append(t)
    t = pd.concat(out, ignore_index=True)
    t["gross_bp"] = 1e4 * t.side * (t.px_out / t.px_in - 1)
    t["cost_sides"] = t.cost_sides.fillna(2)
    t["net_bp"] = t.gross_bp - t.cost_sides * SIDE_BP
    t["year"] = t.day.dt.year
    return t


ALLDAYS = B["SPY"]["days"].union(B["QQQ"]["days"])


def daily_series(x):
    """Daily return in bp of an account split 50/50 between SPY and QQQ, zero on days with no trade."""
    yrs = sorted(x.year.unique())
    idx = ALLDAYS[ALLDAYS.year.isin(yrs)]
    return (x.groupby("day").net_bp.sum() / 2).reindex(idx, fill_value=0.0)


def score(x):
    """t-stat (Sharpe x sqrt(days)) of the daily account return."""
    d = daily_series(x)
    if (x.shape[0] < 10) or d.std() == 0:
        return -9
    return d.mean() / d.std() * math.sqrt(len(d))


def summarize(x, label):
    d = daily_series(x)
    eq = (1 + d / 1e4).cumprod()
    yrs = x.groupby("year").net_bp.sum() / 2 / 100     # % per year (simple sum), $ split evenly across SPY and QQQ
    return dict(test=label, trades=len(x), avg_net_bp=round(x.net_bp.mean(), 2), avg_gross_bp=round(x.gross_bp.mean(), 2),
                win=round(100 * (x.net_bp > 0).mean(), 1),
                t=round(d.mean() / d.std() * math.sqrt(len(d)), 2) if len(d) > 2 else np.nan,
                sharpe=round(d.mean() / d.std() * math.sqrt(252), 2), maxdd=round(100 * (eq / eq.cummax() - 1).min(), 1),
                pct_per_year=round(yrs.mean(), 2), years_up=f"{(yrs > 0).sum()}/{len(yrs)}",
                by_year=" ".join(f"{y}:{v:+.1f}" for y, v in yrs.items()))


if __name__ == "__main__":
    t = all_trades()
    t.to_pickle("trades.pkl")
    stage = sys.argv[1] if len(sys.argv) > 1 else "wf"
    rows = []
    for name in GRIDS:
        s = t[t.strat == name]
        if stage == "wf":
            picks, parts = [], []
            for y in range(2018, 2024):
                tr = s[s.year < y]
                best = max([p for p in tr.param.unique() if p != "buy&hold"], key=lambda p: score(tr[tr.param == p]))
                picks.append(f"{y}:{best}")
                parts.append(s[(s.year == y) & (s.param == best)])
            r = summarize(pd.concat(parts), "walk-forward 2018-2023"); r["strat"] = name; r["picks"] = " ".join(picks)
            rows.append(r)
            # every parameter in-sample 2016-2023, for context
            for p in s.param.unique():
                r = summarize(s[(s.param == p) & (s.year <= 2023) & ((s.year >= 2018) | (p == "zzz"))], f"in-sample 2018-23: {p}"); r["strat"] = name
                rows.append(r)
        else:
            tr = s[s.year <= 2023]
            best = max([p for p in tr.param.unique() if p != "buy&hold"], key=lambda p: score(tr[tr.param == p]))
            r = summarize(s[(s.year >= 2024) & (s.param == best)], f"FINAL EXAM 2024-26 ({best})"); r["strat"] = name
            rows.append(r)
            if "buy&hold" in s.param.values:
                r = summarize(s[(s.year >= 2024) & (s.param == "buy&hold")], "benchmark buy&hold 2024-26"); r["strat"] = name
                rows.append(r)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
    df = pd.DataFrame(rows)
    df.to_csv(f"results_{stage}.csv", index=False)
    for name in GRIDS:
        print("\n==", name)
        print(df[df.strat == name].drop(columns="strat").to_string(index=False))
