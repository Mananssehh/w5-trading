"""Adaptive weights: the bot re-learns how much to trust each variable.

Every `adapt_every_days` (14) it reads the trade journal and adjusts
  * entry weights  - each of the 8 signals, separately on every timeframe
  * timeframe weights - how much the 5m vs 15m confirmation counts
  * exit weights   - each kind of reversal warning
using two things per variable: how often trades won when it supported the
trade (success rate) and how big the gains/losses were (how successful).

Method, per group of variables:
  1. logistic regression predicts win/loss, ridge regression predicts % return
     (recent trades count more: half-life `adapt_half_life_days`)
  2. the two are averaged into one "edge" per variable -> a multiplier
  3. the multiplier is shrunk toward 1 when there are few trades, the weight
     moves only part-way (`adapt_rate`) from its old value, and it is clamped
     to 0.4x-2.5x of the default so no update can swing the strategy wildly.

Exit warnings are judged by what price did in the `clue_followup_minutes`
after each warning appeared during a trade: if it kept going against the
position, the warning was right.

    python adaptive.py            # update now if 14 days have passed
    python adaptive.py --force    # update now regardless
    python adaptive.py --show     # print current weights
    python adaptive.py --reset    # go back to the defaults in config.py
    python adaptive.py --pretrain # starting weights from the simulated history
                                  # (journal_backtest/, made by simulate.py)
Extra journal files can be listed, e.g. journal_backtest/trades.jsonl.
"""
import json
import os
import sys
from typing import Dict, Optional

import numpy as np
import pandas as pd

from config import Config

WEIGHTS_FILE = "learned_weights.json"
HISTORY_FILE = "weights_history.jsonl"
SIGNALS = ["macd", "bollinger", "vwap", "support_resistance", "candles", "chart_patterns", "rsi", "trend", "volume"]
CLUE_TYPES = ["candle", "macd_cross", "rsi_divergence", "rsi_extreme", "key_level",
              "bollinger", "vwap", "chart_pattern", "volume"]
_KEYWORDS = [("candle", "candle"), ("MACD crossed", "macd_cross"), ("divergence", "rsi_divergence"),
             ("RSI at", "rsi_extreme"), ("key level", "key_level"), ("Bollinger", "bollinger"),
             ("VWAP", "vwap"), ("moving average", "ma_cross"), ("chart pattern", "chart_pattern"), ("volume", "volume")]


def clue_type(text: str) -> str:
    for key, name in _KEYWORDS:
        if key in text:
            return name
    return "other"


# ---- lookups used by the strategy -----------------------------------------
def component_weights(cfg: Config, tf: int) -> Dict[str, float]:
    return ((cfg.learned or {}).get("entry") or {}).get(f"{tf}m") or cfg.weights


def htf_weights(cfg: Config) -> Dict[int, float]:
    learned = (cfg.learned or {}).get("htf")
    return {int(k): v for k, v in learned.items()} if learned else cfg.htf_weights


def clue_weight(cfg: Config, text: str) -> float:
    return ((cfg.learned or {}).get("exit") or {}).get(clue_type(text), 1.0)


# ---- learning -------------------------------------------------------------
def _multipliers(X: np.ndarray, win: np.ndarray, size: np.ndarray, sw: np.ndarray) -> np.ndarray:
    """Edge of each column -> multiplier around 1.0."""
    from sklearn.linear_model import LogisticRegression, Ridge
    sd = X.std(axis=0)
    ok = sd > 1e-9
    m = np.ones(X.shape[1])
    if ok.sum() == 0 or len(X) < 20:
        return m
    Xs = (X[:, ok] - X[:, ok].mean(axis=0)) / sd[ok]
    c_win = np.zeros(ok.sum())
    if len(np.unique(win)) == 2:
        c_win = LogisticRegression(C=0.5, max_iter=500).fit(Xs, win, sample_weight=sw).coef_[0]
    lo, hi = np.percentile(size, [5, 95])                     # one freak trade must not dominate
    y = np.clip(size, lo, hi)
    c_size = np.zeros(ok.sum())
    if y.std() > 1e-9:
        c_size = Ridge(alpha=10.0).fit(Xs, (y - y.mean()) / y.std(), sample_weight=sw).coef_
    edge = 0.5 * c_win + 0.5 * (2.0 * c_size)                 # success rate + size of success
    m[ok] = np.exp(np.clip(2.0 * edge, -np.log(2.5), np.log(2.5)))
    return m


def _blend(default: Dict, prev: Dict, mult: np.ndarray, conf: float, rate: float, normalise: str) -> Dict:
    keys = list(default)
    out = {}
    for k, m in zip(keys, mult):
        target = default[k] * (1 + conf * (m - 1))
        w = prev.get(k, default[k]) + rate * (target - prev.get(k, default[k]))
        out[k] = float(np.clip(w, 0.4 * default[k], 2.5 * default[k]))
    total = sum(out.values())
    scale = (1 / total) if normalise == "sum" else (len(out) / total)
    return {k: round(v * scale, 4) for k, v in out.items()}


def _recent(df: pd.DataFrame, col: str, now: pd.Timestamp, cfg: Config):
    df = df.copy()
    df[col] = pd.to_datetime(df[col])
    df = df[(df[col] >= now - pd.Timedelta(days=cfg.adapt_lookback_days)) & (df[col] <= now)]
    age = (now - df[col]).dt.total_seconds().values / 86400
    sw = 0.5 ** (age / cfg.adapt_half_life_days)
    n_eff = sw.sum() ** 2 / max((sw ** 2).sum(), 1e-9) if len(df) else 0
    return df, sw, n_eff


def learn(trades: pd.DataFrame, clues: Optional[pd.DataFrame], cfg: Config, now: pd.Timestamp) -> Optional[dict]:
    """New weights from the journal, or None if there are too few trades."""
    if trades is None or trades.empty:
        return None
    t, sw, n_eff = _recent(trades, "entry_time", now, cfg)
    if len(t) < cfg.adapt_min_trades:
        return None
    conf = n_eff / (n_eff + 150)
    prev = cfg.learned or {}
    win, ret = t["win"].values.astype(int), t["ret_pct"].values.astype(float)
    out = {"updated_at": str(now), "trades_used": int(len(t)), "confidence": round(float(conf), 3),
           "win_rate": round(100 * float(np.average(win, weights=sw)), 1), "entry": {}, "report": {}}

    tfs = [cfg.bar_minutes] + list(cfg.confirm_timeframes)
    for tf in tfs:
        cols = [f"{s}_{tf}m" for s in SIGNALS]
        if not set(cols) <= set(t.columns):
            continue
        X = t[cols].astype(float).fillna(0).values
        mult = _multipliers(X, win, ret, sw)
        default = {s: cfg.weights[s] / sum(cfg.weights.values()) for s in SIGNALS}
        out["entry"][f"{tf}m"] = _blend(default, (prev.get("entry") or {}).get(f"{tf}m", {}), mult, conf,
                                        cfg.adapt_rate, "sum")
        for s, c in zip(SIGNALS, cols):                        # plain numbers for the report
            on = X[:, cols.index(c)] > 0.2
            if on.sum() >= 5:
                out["report"][c] = {"trades": int(on.sum()), "win_pct": round(100 * win[on].mean(), 1),
                                    "avg_ret_pct": round(float(ret[on].mean()), 1)}

    hcols = [f"score_{tf}m" for tf in cfg.confirm_timeframes]
    if hcols and set(hcols) <= set(t.columns):
        mult = _multipliers(t[hcols].astype(float).fillna(0).values, win, ret, sw)
        tot = sum(cfg.htf_weights.get(tf, 1.0) for tf in cfg.confirm_timeframes)
        default = {str(tf): cfg.htf_weights.get(tf, 1.0) / tot for tf in cfg.confirm_timeframes}
        out["htf"] = _blend(default, prev.get("htf") or {}, mult, conf, cfg.adapt_rate, "sum")

    vcols = [f"vote_{s}" for s in SIGNALS]
    if set(vcols) <= set(t.columns) and t[vcols].notna().all(axis=1).sum() >= cfg.adapt_min_trades:
        ok = t[vcols].notna().all(axis=1).values                 # trades taken in "signals" mode
        mult = _multipliers(t.loc[ok, vcols].astype(float).values, win[ok], ret[ok], sw[ok])
        out["votes"] = _blend({s: 1.0 for s in SIGNALS}, prev.get("votes") or {}, mult, conf, cfg.adapt_rate, "mean")
    elif prev.get("votes"):
        out["votes"] = prev["votes"]

    out["exit"] = dict(prev.get("exit") or {c: 1.0 for c in CLUE_TYPES})
    if clues is not None and not clues.empty:
        c, csw, c_eff = _recent(clues, "time", now, cfg)
        if len(c) >= 2 * cfg.adapt_min_trades:
            types = c["types"].fillna("").str.get_dummies(sep="|").reindex(columns=CLUE_TYPES, fill_value=0)
            saved = c["saved_atr"].values.astype(float)
            mult = _multipliers(types.values.astype(float), (saved > 0).astype(int), saved, csw)
            out["exit"] = _blend({k: 1.0 for k in CLUE_TYPES}, prev.get("exit") or {}, mult,
                                 c_eff / (c_eff + 300), cfg.adapt_rate, "mean")
            out["warnings_used"] = int(len(c))
            for k in CLUE_TYPES:
                on = types[k].values == 1
                if on.sum() >= 5:
                    out["report"]["exit:" + k] = {"times": int(on.sum()),
                                                  "right_pct": round(100 * float((saved[on] > 0).mean()), 1),
                                                  "avg_move_saved_atr": round(float(saved[on].mean()), 2)}
    return out


def pretrain(trades: pd.DataFrame, clues: Optional[pd.DataFrame], cfg: Config) -> Optional[dict]:
    """Starting weights from a large simulated history: every trade counts
    (no 90-day window), older ones only slightly less, and the weights move
    the full distance from the defaults (still clamped to 0.4x-2.5x)."""
    import copy
    c = copy.copy(cfg)
    c.learned, c.adapt_lookback_days, c.adapt_half_life_days, c.adapt_rate = None, 100_000, 3650, 1.0
    now = pd.to_datetime(trades["entry_time"]).max() + pd.Timedelta(days=1)
    out = learn(trades, clues, c, now)
    if out:
        out["pretrained_on"] = f"{len(trades)} simulated trades up to {str(now.date())}"
        out["updated_at"] = str(pd.Timestamp.now())
    return out


# ---- persistence / scheduling ---------------------------------------------
def load(cfg: Config, path: str = WEIGHTS_FILE) -> bool:
    if not os.path.exists(path):
        return False
    with open(path) as f:
        cfg.learned = json.load(f)
    return True


def save(learned: dict, path: str = WEIGHTS_FILE) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(learned, f, indent=2)
    os.replace(tmp, path)
    with open(HISTORY_FILE, "a") as f:
        f.write(json.dumps(learned) + "\n")


def _read(paths) -> pd.DataFrame:
    frames = [pd.read_json(p, lines=True) for p in paths if os.path.exists(p) and os.path.getsize(p)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def is_due(cfg: Config, now: pd.Timestamp) -> bool:
    last = (cfg.learned or {}).get("updated_at")
    return last is None or now - pd.Timestamp(last) >= pd.Timedelta(days=cfg.adapt_every_days)


def update_if_due(cfg: Config, now: pd.Timestamp, force: bool = False,
                  trade_paths=("journal/trades.jsonl",), clue_paths=("journal/clues.jsonl",)) -> str:
    """Called by the bot at start-up and while the market is closed."""
    if not cfg.adapt_enabled and not force:
        return "Adaptive weights are switched off (adapt_enabled = False)."
    if not force and not is_due(cfg, now):
        nxt = pd.Timestamp(cfg.learned["updated_at"]) + pd.Timedelta(days=cfg.adapt_every_days)
        return f"Weights last updated {cfg.learned['updated_at'][:10]}; next update {nxt.date()}."
    new = learn(_read(trade_paths), _read(clue_paths), cfg, now)
    if new is None:
        return (f"Not enough trades to learn from yet (need {cfg.adapt_min_trades} in the last "
                f"{cfg.adapt_lookback_days} days); keeping current weights.")
    old = cfg.learned
    cfg.learned = new
    save(new)
    return "Weights updated from %d trades.\n%s" % (new["trades_used"], describe(cfg, old))


def describe(cfg: Config, old: Optional[dict] = None) -> str:
    L = cfg.learned
    if not L:
        return "Using the default weights from config.py (nothing learned yet)."
    old_cfg = Config()
    old_cfg.learned = old
    lines = [f"Learned {L['updated_at'][:16]} from {L['trades_used']} trades "
             f"(win rate {L['win_rate']}%, confidence {L['confidence']})"]
    for tf, w in L.get("entry", {}).items():
        before = component_weights(old_cfg, int(tf[:-1]))
        tot = sum(before.values())
        lines.append(f"  Entry weights {'daily' if tf == '390m' else tf}: " + ", ".join(
            f"{k} {before[k] / tot:.2f}->{v:.2f}" for k, v in w.items()))
    if "htf" in L:
        lines.append("  Timeframe weights: " + ", ".join(f"{'daily' if str(k) == '390' else str(k) + 'm'} {v:.2f}" for k, v in L["htf"].items()))
    if "votes" in L:
        lines.append("  Signal vote weights: " + ", ".join(f"{k} {v:.2f}" for k, v in L["votes"].items()))
    lines.append("  Exit warning weights: " + ", ".join(f"{k} {v:.2f}" for k, v in L.get("exit", {}).items()))
    return "\n".join(lines)


if __name__ == "__main__":
    args = sys.argv[1:]
    cfg_ = Config()
    load(cfg_)
    if "--reset" in args:
        if os.path.exists(WEIGHTS_FILE):
            os.remove(WEIGHTS_FILE)
        print("Back to default weights.")
    elif "--show" in args:
        print(describe(cfg_))
        for k, v in (cfg_.learned or {}).get("report", {}).items():
            print(f"    {k:28s} {v}")
    elif "--pretrain" in args:
        skip = {args[args.index(f) + 1] for f in ("--until", "--out") if f in args}
        files = [a for a in args if not a.startswith("--") and a not in skip]
        tr = _read([f for f in files if "clues" not in f] or ["journal_backtest/trades.jsonl.gz"])
        cl = _read([f for f in files if "clues" in f] or ["journal_backtest/clues.jsonl.gz"])
        if "--until" in args:                                   # hold later years back for testing
            year = int(args[args.index("--until") + 1])
            tr = tr[pd.to_datetime(tr["entry_time"]).dt.year <= year]
            cl = cl[pd.to_datetime(cl["time"]).dt.year <= year]
        out_file = args[args.index("--out") + 1] if "--out" in args else WEIGHTS_FILE
        cfg_.learned = pretrain(tr, cl, cfg_)
        with open(out_file, "w") as fh:
            json.dump(cfg_.learned, fh, indent=2)
        print(f"Saved {out_file}\n" + describe(cfg_))
    else:
        extra = [a for a in args if not a.startswith("--")]
        tp = ["journal/trades.jsonl"] + [p for p in extra if "clues" not in p]
        cp = ["journal/clues.jsonl"] + [p for p in extra if "clues" in p]
        print(update_if_due(cfg_, pd.Timestamp.now(), force="--force" in args, trade_paths=tp, clue_paths=cp))
