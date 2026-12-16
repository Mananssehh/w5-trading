"""Full breakdown of a trade journal: simulated or your own paper/live trades.

    python analyze.py                                   # your trades (journal/trades.jsonl)
    python analyze.py journal_backtest/trades.jsonl.gz  # the simulated trades

"Per contract" figures divide by the number of contracts in each trade, so
big and small trades count the same.
"""
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
MIN_N = 30          # groups smaller than this are too small to read anything into


def load(path: str) -> pd.DataFrame:
    t = pd.read_json(path, lines=True)
    t["entry_time"], t["exit_time"] = pd.to_datetime(t["entry_time"]), pd.to_datetime(t["exit_time"])
    t = t.sort_values("entry_time").reset_index(drop=True)
    t["per_c"] = t["pnl"] / t["qty"]
    return t


def table(t: pd.DataFrame, key, title: str, min_n: int = 1) -> pd.DataFrame:
    g = t.groupby(key, observed=True).agg(
        trades=("win", "size"), win_pct=("win", lambda s: 100 * s.mean()), avg_ret_pct=("ret_pct", "mean"),
        per_contract=("per_c", "mean"), total_pnl=("pnl", "sum"), med_minutes=("minutes", "median")).round(2)
    g = g[g.trades >= min_n]
    print(f"\n{title}\n{g.to_string()}")
    return g


def streak(mask: pd.Series) -> int:
    return int(mask.astype(int).groupby((~mask).cumsum()).sum().max()) if len(mask) else 0


def overview(t: pd.DataFrame) -> dict:
    wins, losses = t[t.pnl > 0], t[t.pnl <= 0]
    days = t.entry_time.dt.normalize().nunique()
    n_sym = t["symbol"].nunique() if "symbol" in t else 1
    payoff = wins.ret_pct.mean() / abs(losses.ret_pct.mean()) if len(wins) and len(losses) else float("nan")
    need = 100 / (1 + payoff) if payoff == payoff else float("nan")
    cum = t.per_c.cumsum()
    dd = (cum - cum.cummax()).min()
    daily = t.groupby(t.entry_time.dt.normalize()).per_c.sum()
    out = dict(trades=len(t), first=str(t.entry_time.min().date()), last=str(t.entry_time.max().date()),
               per_symbol_per_day=round(len(t) / max(days, 1) / n_sym, 1), win_pct=round(100 * t.win.mean(), 1),
               avg_ret_pct=round(t.ret_pct.mean(), 2), avg_win_pct=round(wins.ret_pct.mean(), 1),
               avg_loss_pct=round(losses.ret_pct.mean(), 1), payoff=round(payoff, 2), breakeven_win_pct=round(need, 1),
               per_contract=round(t.per_c.mean(), 2), total_pnl=round(t.pnl.sum()),
               best_trade_pct=float(t.ret_pct.max()), worst_trade_pct=float(t.ret_pct.min()),
               longest_losing_streak=streak(t.win == 0), longest_winning_streak=streak(t.win == 1),
               max_drawdown_per_contract=round(float(dd)), winning_days_pct=round(100 * (daily > 0).mean(), 1),
               median_minutes=float(t.minutes.median()))
    print("OVERVIEW")
    print(f"  {out['trades']:,} trades, {out['first']} to {out['last']}, about {out['per_symbol_per_day']} per symbol per day")
    print(f"  Win rate {out['win_pct']}%.  Average win {out['avg_win_pct']:+.1f}%, average loss {out['avg_loss_pct']:+.1f}% "
          f"-> a win is {out['payoff']}x a loss, so it needs {out['breakeven_win_pct']}% wins to break even")
    print(f"  Average trade {out['avg_ret_pct']:+.2f}% of premium, {out['per_contract']:+.2f} $ per contract.  Total {out['total_pnl']:+,} $")
    print(f"  Best {out['best_trade_pct']:+.0f}%, worst {out['worst_trade_pct']:+.0f}%.  Longest losing streak {out['longest_losing_streak']}, "
          f"winning {out['longest_winning_streak']}.  Winning days {out['winning_days_pct']}%")
    print(f"  Deepest drawdown: {out['max_drawdown_per_contract']:+,} $ per contract traded.  Median hold {out['median_minutes']:.0f} min")
    return out


def costs(t: pd.DataFrame, slippage: float = 0.01, fee: float = 0.05) -> None:
    prem = t.entry.mean()
    rt = 100 * (t.entry + t.exit) * slippage + 2 * fee             # per contract, round trip
    print("\nCOSTS (per contract, round trip)")
    print(f"  Average premium paid ${prem:.2f} (${100 * prem:,.0f} per contract)")
    if "exit_vs_mid_pct" in t and t["exit_vs_mid_pct"].notna().any():
        print(f"  Measured from your fills: paid {t['entry_vs_mid_pct'].mean():+.2f}% vs mid going in, "
              f"{t['exit_vs_mid_pct'].mean():+.2f}% coming out")
    else:
        print(f"  Assumed in the simulation: {100 * slippage:.1f}% slippage per fill + ${fee:.2f} fees = about ${rt.mean():.2f} per trade")
        print(f"  Result before those costs: {t.per_c.mean() + rt.mean():+.2f} $ per contract.  After: {t.per_c.mean():+.2f} $")
        print(f"  If slippage were half that: about {t.per_c.mean() + rt.mean() / 2:+.2f} $ per contract")


def signals_at_entry(t: pd.DataFrame) -> None:
    if "alerts" not in t:
        return
    flags = t["alerts"].fillna("").str.get_dummies(sep="|")
    rows = []
    for c in flags.columns[flags.sum() >= 100]:
        on = flags[c] == 1
        rows.append((c, int(on.sum()), 100 * t.win[on].mean(), t.ret_pct[on].mean(), t.per_c[on].mean()))
    if not rows:
        return
    r = pd.DataFrame(rows, columns=["showing at entry", "trades", "win_pct", "avg_ret_pct", "per_contract"]).round(2)
    r = r.sort_values("avg_ret_pct", ascending=False)
    print(f"\nPATTERNS SHOWING AT ENTRY (100+ trades each; all trades average {t.ret_pct.mean():+.2f}%)")
    print("  best 8:\n" + r.head(8).to_string(index=False))
    print("  worst 8:\n" + r.tail(8).to_string(index=False))
    sig = [c for c in t.columns if c.endswith(("_1m", "_5m", "_15m", "_390m")) and not c.startswith(("score", "agree", "x_", "vote"))]
    rows = []
    for c in sig:
        v = pd.to_numeric(t[c], errors="coerce")
        for lab, m in (("with trade", v > 0.2), ("against trade", v < -0.2)):
            if m.sum() >= 150:
                rows.append((c.replace("_390m", "_daily"), lab, int(m.sum()), 100 * t.win[m].mean(), t.ret_pct[m].mean()))
    if rows:
        r = pd.DataFrame(rows, columns=["signal", "pointing", "trades", "win_pct", "avg_ret_pct"]).round(2)
        r = r.sort_values("avg_ret_pct", ascending=False)
        print("\nSIGNALS AT ENTRY (direction-aligned; 150+ trades each)")
        print("  best 8:\n" + r.head(8).to_string(index=False))
        print("  worst 8:\n" + r.tail(8).to_string(index=False))


def analyze(path: str) -> dict:
    t = load(path)
    out = overview(t)
    t["year"] = t.entry_time.dt.year
    table(t, "year", "BY YEAR")
    if "symbol" in t:
        table(t, "symbol", "BY SYMBOL")
    table(t, "right", "CALLS vs PUTS")
    if "setup" in t:
        table(t, "setup", "BY ENTRY TYPE (model = direction model, rsi_scalp = RSI at an extreme)")
    if "mode" in t:
        t["trade_type"] = np.where(t["mode"] == "runner", "longer trade", "scalp")
        table(t, "trade_type", "SCALPS vs LONGER TRADES")
    t["ended"] = np.where(t["mode"] == "runner", "longer: ", "scalp: ") + t["reason_type"] if "mode" in t else t["reason_type"]
    out["exits"] = table(t, "ended", "HOW TRADES ENDED", MIN_N)
    if "agreement" in t:
        table(t, "agreement", "BY HOW MANY LARGER TIMEFRAMES AGREED (the budget rule: 0 -> 0.5x ... 3 -> 1.5x)")
    t["hour"] = t.entry_time.dt.hour
    table(t, "hour", "BY HOUR OF ENTRY")
    t["held"] = pd.cut(t.minutes, [-1, 5, 10, 20, 45, 120, 1000], labels=["0-5 min", "6-10", "11-20", "21-45", "46-120", "over 120"])
    table(t, "held", "BY TIME HELD")
    if "mode" in t and (t["mode"] == "runner").any():
        r = t[t["mode"] == "runner"]
        print(f"\nLONGER TRADES: {len(r)} ({100 * len(r) / len(t):.1f}% of trades), average {r.ret_pct.mean():+.2f}%, "
              f"best {r.ret_pct.max():+.0f}%")
        print("  profit-taking steps reached:", r.partials.value_counts().sort_index().to_dict(),
              "(0 = never reached the first step)")
        print(f"  ever up 25%+: {int((r.best_pct >= 25).sum())}, 50%+: {int((r.best_pct >= 50).sum())}, "
              f"75%+: {int((r.best_pct >= 75).sum())}, 150%+: {int((r.best_pct >= 150).sum())}")
    print(f"\nHOW FAR TRADES WENT: half were up at least {t.best_pct.median():.1f}% at some point and down at least "
          f"{abs(t.worst_pct.median()):.1f}% at some point")
    costs(t)
    signals_at_entry(t)
    q = t.set_index("entry_time").per_c.resample("QE").sum()
    out["quarterly_per_contract"] = q[q != 0].round(0)
    return out


if __name__ == "__main__":
    analyze(sys.argv[1] if len(sys.argv) > 1 else "journal/trades.jsonl")
