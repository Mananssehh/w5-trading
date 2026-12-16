"""End-of-day report.

    python report.py                # today
    python report.py 2026-11-16     # a given day
    python report.py all            # everything in the journal so far

The bot also writes it by itself after the close (journal/reports/<date>.txt).
It reads the journal only, so it is safe to run while the bot is running.
"""
import json
import os
import sys

import pandas as pd

import journal


def _read(name: str, folder: str) -> pd.DataFrame:
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path) as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def _on(df: pd.DataFrame, col: str, day: str) -> pd.DataFrame:
    if df.empty or day == "all":
        return df
    return df[df[col].astype(str).str[:10] == day]


def _money(x: float) -> str:
    return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"


def _group(t: pd.DataFrame, by: str, label: str) -> list:
    """One line per group: trades, win rate, total and average profit per contract."""
    if by not in t or t.empty:
        return []
    out = [f"  {label}"]
    for key, g in sorted(t.groupby(t[by].fillna("").astype(str)), key=lambda kv: -kv[1].pnl.sum()):
        per = (g.pnl / g.qty).mean()
        out.append(f"    {(key or '-')[:38]:<38} {len(g):>3} trades  {100 * g.win.mean():>3.0f}% won  "
                   f"{_money(g.pnl.sum()):>8}  ({_money(per)} per contract)")
    return out


def build(day: str, folder: str = journal.LIVE_DIR) -> str:
    trades = _on(_read("trades.jsonl", folder), "exit_time", day)
    alerts = _on(_read("alerts.jsonl", folder), "time", day)
    skipped = _on(_read("skipped.jsonl", folder), "exit_time", day)
    if trades.empty and alerts.empty and skipped.empty:
        return ""
    L = [f"REPORT FOR {day.upper()}", "=" * 60]

    # ---- trades ---------------------------------------------------------
    if trades.empty:
        L.append("No trades were closed.")
    else:
        t = trades
        wins, losses = t[t.pnl > 0], t[t.pnl <= 0]
        L += [f"Trades closed: {len(t)}   won {len(wins)}, lost {len(losses)}  ({100 * t.win.mean():.0f}% won)",
              f"Profit after fees: {_money(t.pnl.sum())}   ({_money((t.pnl / t.qty).mean())} per contract per trade)",
              f"Average win {_money(wins.pnl.mean()) if len(wins) else '-'}, average loss {_money(losses.pnl.mean()) if len(losses) else '-'}",
              f"Average time held: {t.minutes.mean():.0f} min   (shortest {t.minutes.min()}, longest {t.minutes.max()})"]
        best, worst = t.loc[t.pnl.idxmax()], t.loc[t.pnl.idxmin()]
        L += [f"Best:  {best.contract} {_money(best.pnl)} ({best.ret_pct:+.0f}%), {best.reason}",
              f"Worst: {worst.contract} {_money(worst.pnl)} ({worst.ret_pct:+.0f}%), {worst.reason}", ""]
        L += _group(t, "underlying", "By symbol")
        L += _group(t, "right", "Calls vs puts")
        L += _group(t, "setup", "By type of entry")
        L += _group(t, "mode", "Scalps vs longer trades")
        L += _group(t, "reason_type", "By reason for selling")
        if "entry_vs_mid_pct" in t and t.entry_vs_mid_pct.notna().any():
            L += ["", f"Order prices: bought {t.entry_vs_mid_pct.mean():+.1f}% from the mid price on average"
                  + (f", sold {t.exit_vs_mid_pct.mean():+.1f}%" if "exit_vs_mid_pct" in t else "")
                  + "  (the simulations assumed 1% each way)"]

    # ---- alerts ---------------------------------------------------------
    buys = alerts[alerts.kind.astype(str).str.startswith("BUY")] if not alerts.empty else alerts
    if not buys.empty:
        acted = buys.action.astype(str)
        L += ["", f"Buy signals: {len(buys)}   bought {int((acted == 'bought').sum())}, not taken {int((acted != 'bought').sum())}"]
        why = acted[acted != "bought"].str.replace(r"\(.*?\)", "", regex=True).str.replace(r"[-+]?\d+\.\d+x?", "", regex=True)
        why = why.str.replace(r"\s+", " ", regex=True).str.strip()
        why = why.str.replace("expected gain is the cost", "expected gain too small for the cost").str.replace(r" at \d\d:\d\d$", "", regex=True)
        for reason, n in why.value_counts().items():
            L.append(f"    {n:>3}  {reason}")

    # ---- skipped trades followed on paper ---------------------------------
    if not skipped.empty:
        s = skipped.copy()
        s["filter"] = s.skip_reason.astype(str).str.split(":").str[0]
        L += ["", "Skipped trades followed on paper (what they would have done, per contract):"]
        for key, g in s.groupby("filter"):
            per = (g.pnl / g.qty).mean()
            verdict = "the filter saved money" if per < 0 else "the filter cost money"
            L.append(f"    {key:<14} {len(g):>3} followed  {100 * g.win.mean():>3.0f}% would have won  "
                     f"{_money(per)} each on average -> {verdict}")
        L.append("    (a handful of trades proves nothing; judge this over weeks, with `python report.py all`)")
    return "\n".join(L)


def write(day: str, folder: str = journal.LIVE_DIR) -> str:
    text = build(day, folder)
    if text:
        os.makedirs(os.path.join(folder, "reports"), exist_ok=True)
        with open(os.path.join(folder, "reports", f"{day}.txt"), "w") as f:
            f.write(text + "\n")
    return text


if __name__ == "__main__":
    day = sys.argv[1] if len(sys.argv) > 1 else str(pd.Timestamp.now(tz="America/New_York").date())
    print(write(day) or f"Nothing in the journal for {day}.")
