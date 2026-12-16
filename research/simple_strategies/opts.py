"""Rough options version: replace each share trade by buying a near-the-money call (long) or put (short)
with DTE trading days left at entry, priced with Black-Scholes.
  IV = 1.15 x realised vol of the prior 20 daily returns (floor 10%)  -- real IV is usually above realised.
  Time decay: each trading day = 1/252 year; 60% of a day's decay counted overnight, 40% during the session.
  Costs: 1% of premium slippage per fill + $0.05/contract per side (as in the earlier bot test).
Prints average return per trade as % of premium paid, and the account result if each trade risks 1% of the
account in premium (per symbol)."""
import math, sys, numpy as np, pandas as pd
from strats import B, daily

import os
IVM = float(os.environ.get("IVM", 1.15))
N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(S, K, T, v, call):
    if T <= 1e-6:
        return max(S - K, 0) if call else max(K - S, 0)
    d1 = (math.log(S / K) + 0.5 * v * v * T) / (v * math.sqrt(T)); d2 = d1 - v * math.sqrt(T)
    return S * N(d1) - K * N(d2) if call else K * N(-d2) - S * N(-d1)


IV = {}
for sym in ("SPY", "QQQ"):
    b, d, o, c, prevc = daily(sym)
    r = pd.Series(np.log(c)).diff()
    rv = r.rolling(20).std().shift(1) * math.sqrt(252)       # known before the day starts
    IV[sym] = pd.Series(np.maximum(IVM * rv.values, 0.10), index=d)


def elapsed_days(t):
    on = int(t.overnight)
    mins = (t.s_out - (t.s_in if not on else 389)) if not on else (t.s_out + 1)
    return 0.6 * on + 0.4 * mins / 390


def price_trades(t, dte):
    out = []
    for r in t.itertuples():
        iv = IV[r.sym].get(r.day - pd.Timedelta(days=1) if r.overnight else r.day, np.nan)
        if r.overnight:   # entry was the previous close: use previous day's IV
            iv = IV[r.sym].asof(r.day - pd.Timedelta(hours=1))
        if np.isnan(iv):
            out.append(np.nan); continue
        call = r.side > 0
        K = round(r.px_in)
        T0 = dte / 252
        T1 = max(T0 - elapsed_days(r) / 252, 0)
        p0 = bs(r.px_in, K, T0, iv, call); p1 = bs(r.px_out, K, T1, iv, call)
        fee = 0.0005
        buy = p0 * 1.01 + fee; sell = max(p1 * 0.99 - fee, 0)
        out.append(100 * (sell / buy - 1))
    return np.array(out)


if __name__ == "__main__":
    t = pd.read_pickle("trades.pkl")
    picks = [a.split("=") for a in sys.argv[2:]]     # strat-prefix=param
    yrs = {"wf": range(2018, 2024), "exam": range(2024, 2027)}[sys.argv[1]]
    for pref, param in picks:
        s = t[t.strat.str.startswith(pref) & (t.param == param) & t.year.isin(yrs)].copy()
        for dte in (1, 3, 5):
            if s.overnight.any() and dte == 1 and (s.s_in == 389).all() and (s.s_out == 389).all():
                continue
            s["opt"] = price_trades(s, dte)
            s2 = s.dropna(subset=["opt"])
            acct = s2.groupby("year").opt.sum() / 100 * 1.0 / 2   # 1% of account risked per trade, 50/50 symbols -> % per year
            print(f"{pref[:28]:28s} {param:10s} DTE{dte}: trades {len(s2):5d}  avg/trade {s2.opt.mean():+6.1f}%  "
                  f"median {s2.opt.median():+6.1f}%  win {100*(s2.opt>0).mean():4.1f}%  "
                  f"acct %/yr (1% risk) {acct.mean():+5.1f}  by year " + " ".join(f"{y}:{v:+.1f}" for y, v in acct.items()))
