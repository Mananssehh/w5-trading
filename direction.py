"""Direction model: decides when to buy a call or a put.

The hand-written rules (score thresholds) turned out to have almost no
ability to predict the next move, so entries can instead come from a model
trained on about 2 million 1-minute bars. For every bar it sees all signal
values on 1m/5m/15m plus volatility and time of day, and predicts the
underlying's move over the next 60 minutes. It only trades its most
confident `model_quantile` of bars (default: top 2% bullish -> call,
bottom 2% bearish -> put).

    python research_edge.py extract          # build the training table (needs cache/)
    python direction.py train-signals        # one model per signal -> signal_models.joblib
    python direction.py train                # one combined model -> direction.joblib
    python direction.py train --until 2016   # hold later years back for testing

Used when `entry_mode = "model"` in config.py.
"""
import glob
import sys

import joblib
import numpy as np
import pandas as pd

from adaptive import SIGNALS
from config import Config
from quant import Q_FEATURES

MODEL_FILE = "direction.joblib"
MODEL_EXTRAS = ["rsi", "atr_pct", "bb_width", "vol_ratio", "vwap_dist_atr", "vol_trend", "pctb", "mom"] + Q_FEATURES
_DEFAULT = Config()


def bar_features(snap, htf, now: pd.Timestamp) -> dict:
    """Everything the model sees for one bar. Scores are recomputed with the
    default weights so learned weights can't shift the model's inputs."""
    w = _DEFAULT.weights
    tot = sum(w.values())
    score = lambda comps: sum(w[k] * comps[k] for k in SIGNALS) / tot
    r = {"minute": now.hour * 60 + now.minute - 570, "score_1m": score(snap.components),
         "atr_bp": 1e4 * snap.atr / snap.price, **{f"x_{k}": snap.extras.get(k, np.nan) for k in MODEL_EXTRAS}}
    for k in SIGNALS:
        r[f"{k}_1m"] = snap.components[k]
    hw, blend, wsum = _DEFAULT.htf_weights, 0.0, 0.0
    for tf, hs in htf.snaps.items():
        r[f"score_{tf}m"] = score(hs.components)
        blend += hw.get(tf, 1.0) * r[f"score_{tf}m"]
        wsum += hw.get(tf, 1.0)
        for k in SIGNALS:
            r[f"{k}_{tf}m"] = hs.components[k]
        r[f"x_pctb_{tf}m"] = hs.extras.get("pctb", np.nan)       # where price sits inside that timeframe's bands
        r[f"x_rsi_{tf}m"] = hs.extras.get("rsi", np.nan)
    r["htf"] = blend / wsum
    return r


QUANTILES = (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50)


class _EntryModel:
    """Shared behaviour: turn a score into buy signals and reversal readings.
    `cuts[q]` = (level only the top q of historical scores exceed, level only
    the bottom q fall below)."""
    cuts: dict
    quantile: float
    _memo = (None, None)

    def score(self, snap, htf, now) -> float:
        raise NotImplementedError

    def _score(self, snap, htf, now) -> float:
        key = (snap.time, snap.price, snap.atr)
        if self._memo[0] != key:
            self._memo = (key, self.score(snap, htf, now))
        return self._memo[1]

    def signal(self, snap, htf, now, long_only: bool = False):
        """"CALL", "PUT" or None."""
        if htf is None:
            return None
        p = self._score(snap, htf, now)
        hi, lo = self.cuts[self.quantile]
        if p >= hi:
            return "CALL"
        if p <= lo and not long_only:
            return "PUT"
        return None

    def expected_move(self, snap, htf, now) -> float:
        """The model's forecast for the next 60 minutes, in dollars of the
        underlying (positive = up). The model predicts in units of the
        1-minute ATR, so this is prediction x ATR."""
        if htf is None:
            return 0.0
        p = self._score(snap, htf, now)
        return float(p * snap.atr) if p == p else 0.0

    def confidence(self, direction: int, snap, htf, now) -> float:
        """The rarest level the current reading reaches in the trade's
        direction: 0.01 = among the most extreme 1% of historical readings.
        1.0 = nothing special."""
        if htf is None:
            return 1.0
        p = self._score(snap, htf, now)
        best = 1.0
        for q, (hi, lo) in self.cuts.items():
            if (p >= hi if direction == 1 else p <= lo):
                best = min(best, q)
        return best

    def reversal(self, direction: int, snap, htf, now, q: float) -> bool:
        """Is the model now pointing against a position, at least as strongly
        as its q-quantile on the other side? (q = 0.5: merely below/above its median)"""
        if htf is None:
            return False
        p = self._score(snap, htf, now)
        hi, lo = self.cuts[q]
        return p <= lo if direction == 1 else p >= hi


class DirectionModel(_EntryModel):
    def __init__(self, path: str = MODEL_FILE, quantile: float = 0.02):
        d = joblib.load(path)
        self.model, self.cols, self.info, self.cuts, self.quantile = d["model"], d["columns"], d["info"], d["cuts"], quantile

    def score(self, snap, htf, now) -> float:
        f = bar_features(snap, htf, now)
        return float(self.model.predict(np.array([[f.get(c, np.nan) for c in self.cols]], dtype=float))[0])

    predict = score


class CachedPredictions(_EntryModel):
    """Backtesting only: the model's predictions looked up from a table made
    in advance (same numbers, much faster than predicting bar by bar)."""

    def __init__(self, pred: pd.Series, cuts: dict, quantile: float):
        self.pred, self.cuts, self.quantile, self.info = pred.to_dict(), cuts, quantile, {"cached": len(pred)}

    def score(self, snap, htf, now) -> float:
        return self.pred.get(snap.time, float("nan"))


CONTEXT = ["minute", "atr_bp", "x_bb_width", "x_vol_ratio"]          # time of day and volatility
RAW = {"rsi": ["x_rsi", "x_rsi_5m", "x_rsi_15m", "x_rsi_390m"], "vwap": ["x_vwap_dist_atr"],   # a signal's own raw readings
       "bollinger": ["x_pctb", "x_pctb_5m", "x_pctb_15m", "x_pctb_390m"], "volume": ["x_vol_trend"]}
SIGNAL_FILE = "signal_models.joblib"


def signal_columns(k: str) -> list:
    return [f"{k}_1m", f"{k}_5m", f"{k}_15m", f"{k}_390m"] + RAW.get(k, []) + CONTEXT


class SignalEnsemble(_EntryModel):
    """One small model per signal. Each sees only its own signal on 1m, 5m and
    15m (cross-referenced), plus time of day and volatility so it can learn
    when that signal tends to work, and gives a vote: the move it expects
    over the next 60 minutes. Votes are combined using one weight per signal;
    the weights start equal and are re-learned from live results every two
    weeks (adaptive.py). Trades are taken only when the combined vote is in
    its most extreme `model_quantile` of historical values."""

    def __init__(self, path: str = SIGNAL_FILE, quantile: float = 0.02, cfg=None):
        d = joblib.load(path)
        self.models, self.info, self.cfg, self.cuts, self.quantile = d["models"], d["info"], cfg, d["cuts"], quantile

    def weights(self) -> dict:
        learned = ((self.cfg.learned or {}).get("votes") if self.cfg else None) or {}
        return {k: learned.get(k, 1.0) for k in SIGNALS}

    def votes(self, snap, htf, now) -> dict:
        f = bar_features(snap, htf, now)
        return {k: float(self.models[k].predict(np.array([[f.get(c, np.nan) for c in signal_columns(k)]], dtype=float))[0])
                for k in SIGNALS}

    def score(self, snap, htf, now) -> float:
        self.last_votes = self.votes(snap, htf, now)          # kept for the alert and the journal
        w = self.weights()
        return sum(w[k] * self.last_votes[k] for k in SIGNALS) / sum(w.values())


def _table(until=None) -> pd.DataFrame:
    df = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob("cache_feat/*.feat.pkl"))], ignore_index=True)
    return df[df.t.dt.year <= until] if until else df


def train_signals(until=None, out=SIGNAL_FILE) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor
    df = _table(until)
    tr = df.dropna(subset=["fwd60"]).iloc[::3]
    y = (tr.fwd60 / tr.atr_bp).clip(-15, 15).values
    models, preds = {}, []
    for k in SIGNALS:
        X = tr[signal_columns(k)].values.astype(float)
        models[k] = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=500,
                                                  l2_regularization=5.0, random_state=0).fit(X, y)
        preds.append(models[k].predict(X))
    avg = np.mean(preds, axis=0)
    cuts = {q: (float(np.quantile(avg, 1 - q)), float(np.quantile(avg, q))) for q in QUANTILES}
    info = {"bars": int(len(tr)), "from": str(df.t.min().date()), "to": str(df.t.max().date())}
    joblib.dump({"models": models, "cuts": cuts, "info": info}, out)
    return info


def load(cfg):
    """The entry model for cfg.entry_mode, or None for plain rules."""
    if cfg.entry_mode == "signals":
        return SignalEnsemble(cfg.signal_models_file, cfg.model_quantile, cfg)
    if cfg.entry_mode == "model":
        return DirectionModel(cfg.direction_file, cfg.model_quantile)
    return None


def train(until=None, out=MODEL_FILE) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor
    df = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob("cache_feat/*.feat.pkl"))], ignore_index=True)
    if until:
        df = df[df.t.dt.year <= until]
    cols = [c for c in df.columns if c not in ("t", "year", "sym") and not c.startswith("fwd")]
    tr = df.dropna(subset=["fwd60"]).iloc[::3]                    # thin overlapping samples
    X = tr[cols].values.astype(float)
    y = (tr.fwd60 / tr.atr_bp).clip(-15, 15).values             # next-60-minute move in units of volatility
    model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=500,
                                          l2_regularization=5.0, random_state=0).fit(X, y)
    pred = model.predict(X)
    cuts = {q: (float(np.quantile(pred, 1 - q)), float(np.quantile(pred, q))) for q in QUANTILES}
    info = {"bars": int(len(tr)), "from": str(df.t.min().date()), "to": str(df.t.max().date())}
    joblib.dump({"model": model, "columns": cols, "cuts": cuts, "info": info}, out)
    return info


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["train-signals"]:
        until = int(a[a.index("--until") + 1]) if "--until" in a else None
        print(train_signals(until, a[a.index("--out") + 1] if "--out" in a else SIGNAL_FILE))
    elif a[:1] == ["train"]:
        until = int(a[a.index("--until") + 1]) if "--until" in a else None
        out = a[a.index("--out") + 1] if "--out" in a else MODEL_FILE
        print(train(until, out))
    else:
        print(joblib.load(MODEL_FILE)["info"])
