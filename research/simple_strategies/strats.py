"""Simple, well-known SPY/QQQ strategies. Each returns a DataFrame of trades:
day, sym, side(+1/-1), entry price, exit price, entry slot, exit slot, overnight(bool), param.
Slot = minute since 9:30 (0..389); exits at slot 389 use the 15:59 bar close (~4pm)."""
import numpy as np, pandas as pd

B = pd.read_pickle("bars.pkl")
FOMC = pd.DatetimeIndex(open("fomc.txt").read().split())


def daily(sym):
    b = B[sym]; d = b["days"]
    o, c = b["open"][:, 0], b["close"][:, -1]
    prevc = np.r_[np.nan, c[:-1]]
    gapdays = np.r_[99, np.diff(d.values).astype("timedelta64[D]").astype(int)]
    prevc[gapdays > 4] = np.nan            # skip gaps that hide a dropped half-day
    return b, d, o, c, prevc


def T(rows, param):
    t = pd.DataFrame(rows, columns=["day", "sym", "side", "px_in", "px_out", "s_in", "s_out", "overnight"])
    t["param"] = param
    return t


def overnight(sym, mode):
    b, d, o, c, prevc = daily(sym)
    ma = pd.Series(c).rolling(200).mean().values
    rows = []
    for i in range(1, len(d)):
        if np.isnan(prevc[i]):
            continue
        if mode == "trend" and not (c[i - 1] > ma[i - 1]):
            continue
        rows.append((d[i], sym, 1, prevc[i], o[i], 389, 0, True))
    return T(rows, mode)


def orb(sym, n, kind):
    """kind 'break': enter on first 1-min close outside the first-n-minute range.
       kind 'candle': enter at minute n in the direction of the first n-minute candle.
       Stop at the opposite side of the range; else exit at the close."""
    b, d, *_ = daily(sym)
    O, H, L, C = b["open"], b["high"], b["low"], b["close"]
    rows = []
    for i in range(len(d)):
        hi, lo = H[i, :n].max(), L[i, :n].min()
        if kind == "candle":
            side = np.sign(C[i, n - 1] - O[i, 0])
            if side == 0:
                continue
            s = n; px = O[i, n]
        else:
            cc = C[i, n:]
            up = np.where(cc > hi)[0]; dn = np.where(cc < lo)[0]
            fu = up[0] if len(up) else 999; fd = dn[0] if len(dn) else 999
            if fu == 999 and fd == 999:
                continue
            side = 1 if fu < fd else -1
            s = n + min(fu, fd) + 1
            if s >= 389:
                continue
            px = O[i, s]
        stop = lo if side == 1 else hi
        if side == 1:
            hit = np.where(L[i, s:] <= stop)[0]
        else:
            hit = np.where(H[i, s:] >= stop)[0]
        if len(hit):
            e = s + hit[0]
            out = min(stop, O[i, e]) if side == 1 else max(stop, O[i, e])   # gap through the stop fills worse
        else:
            e = 389; out = C[i, 389]
        rows.append((d[i], sym, side, px, out, s, e, False))
    return T(rows, f"{kind}{n}")


def gap(sym, thr, mode):
    """Gap of at least thr% at the open. 'fade': bet it closes back toward yesterday's close
       (target = yesterday's close, else exit at the close). 'follow': bet it keeps going, exit at close."""
    b, d, o, c, prevc = daily(sym)
    H, L, C = b["high"], b["low"], b["close"]
    rows = []
    for i in range(len(d)):
        if np.isnan(prevc[i]):
            continue
        g = o[i] / prevc[i] - 1
        if abs(g) < thr / 100:
            continue
        side = -np.sign(g) if mode == "fade" else np.sign(g)
        e, out = 389, C[i, 389]
        if mode == "fade":
            tgt = prevc[i]
            hit = np.where(H[i] >= tgt)[0] if side == 1 else np.where(L[i] <= tgt)[0]
            if len(hit):
                e, out = hit[0], tgt
        rows.append((d[i], sym, side, o[i], out, 0, e, False))
    return T(rows, f"{mode}{thr}")


def lasthalf(sym, sig, thr, mode):
    """Intraday momentum (Gao, Han, Li & Zhou 2018): the first half hour's return predicts the last half hour.
       sig 'on': yesterday's close -> 10:00. sig 'day': 9:30 open -> 10:00. Trade 15:30 -> close."""
    b, d, o, c, prevc = daily(sym)
    C, O = b["close"], b["open"]
    rows = []
    for i in range(len(d)):
        base = prevc[i] if sig == "on" else o[i]
        if np.isnan(base):
            continue
        r = C[i, 29] / base - 1
        if abs(r) < thr / 100:
            continue
        side = np.sign(r) * (1 if mode == "mom" else -1)
        rows.append((d[i], sym, side, O[i, 360], C[i, 389], 360, 389, False))
    return T(rows, f"{mode}-{sig}{thr}")


def fomc(sym, entry):
    """Pre-FOMC drift (Lucca & Moench 2015): long into the 2pm statement, out at 1:59pm."""
    b, d, o, c, prevc = daily(sym)
    C = b["close"]
    rows = []
    for i in range(len(d)):
        if d[i] not in FOMC:
            continue
        if entry == "prevclose":
            if np.isnan(prevc[i]):
                continue
            rows.append((d[i], sym, 1, prevc[i], C[i, 268], 389, 268, True))
        else:
            rows.append((d[i], sym, 1, o[i], C[i, 268], 0, 268, False))
    return T(rows, entry)


def trend(sym, L):
    """Daily trend filter: hold from close to close while yesterday's close > L-day average, else cash.
       L=0 means always hold (buy & hold benchmark). Costs only when switching in or out."""
    b, d, o, c, prevc = daily(sym)
    ma = pd.Series(c).rolling(max(L, 1)).mean().values
    inpos = np.r_[False, (c[:-1] > ma[:-1]) if L else np.ones(len(c) - 1, bool)]
    rows, sides = [], []
    for i in range(1, len(d)):
        if not inpos[i]:
            continue
        rows.append((d[i], sym, 1, c[i - 1], c[i], 389, 389, True))
        sides.append((not inpos[i - 1]) + (i + 1 >= len(d) or not inpos[i + 1]))
    t = T(rows, f"ma{L}" if L else "buy&hold")
    t["cost_sides"] = sides
    return t


GRIDS = {
    "Overnight hold (buy close, sell next open)": (overnight, [("all",), ("trend",)]),
    "Opening-range breakout": (orb, [(n, k) for n in (5, 15, 30) for k in ("break", "candle")]),
    "Gap fade / gap-and-go": (gap, [(t, m) for t in (0.25, 0.5, 0.75, 1.0) for m in ("fade", "follow")]),
    "Last-half-hour momentum / reversal": (lasthalf, [(s, t, m) for s in ("on", "day") for t in (0, 0.25, 0.5) for m in ("mom", "rev")]),
    "Pre-Fed-decision drift": (fomc, [("prevclose",), ("open",)]),
    "Trend filter swing (vs buy & hold)": (trend, [(0,), (50,), (100,), (200,)]),
}
