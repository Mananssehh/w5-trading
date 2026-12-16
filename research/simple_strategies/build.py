"""Build per-day arrays of 1-minute bars (390 slots) for SPY and QQQ."""
import glob, numpy as np, pandas as pd, sys
D = sys.argv[1]
out = {}
for sym in ("SPY", "QQQ"):
    df = pd.concat([pd.read_csv(f, parse_dates=["timestamp"]) for f in sorted(glob.glob(f"{D}/{sym}_*.csv"))])
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    df["day"] = df.index.normalize()
    df["slot"] = (df.index.hour * 60 + df.index.minute) - 570
    days = df.day.unique()
    arr = {k: np.full((len(days), 390), np.nan) for k in ("open", "high", "low", "close")}
    di = pd.Index(days).get_indexer(df.day)
    for k in arr:
        arr[k][di, df.slot.values] = df[k].values
    # forward-fill missing minutes for close; open/high/low use close fill
    c = pd.DataFrame(arr["close"]).ffill(axis=1).bfill(axis=1).values
    for k in ("open", "high", "low"):
        a = arr[k]; m = np.isnan(a); a[m] = c[m]
    arr["close"] = c
    out[sym] = dict(days=pd.DatetimeIndex(days), **arr)
    print(sym, len(days), days[0], days[-1], "missing frac", np.isnan(pd.DataFrame(arr['close']).values).mean())
pd.to_pickle(out, "bars.pkl")
