"""Picks WHICH option to buy, using the greeks.

For every candidate (several strikes x several expiries) it works out, in
dollars per share, what happens over the expected hold if the underlying
makes a typical move:

    reward if right = delta x move + 1/2 gamma x move^2     (gamma helps)
    loss if wrong   = delta x move - 1/2 gamma x move^2     (gamma cushions)
    costs           = theta decay over the hold
                    + the bid/ask spread (paid once in, once out)
                    + vega x how far this contract's IV sits above its
                      neighbours (overpaying for volatility)

    score = (reward - costs) / (loss + costs)

and buys the highest score among contracts that pass the filters: delta in
the allowed band, theta burn and spread not too large, enough open interest.
The "typical move" is the current ATR scaled to the expected hold time.
Greeks missing from the data feed are computed with Black-Scholes.
"""
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from config import Config

YEAR_SECONDS = 365 * 24 * 3600


@dataclass
class Quote:
    symbol: str
    right: str               # "CALL" / "PUT"
    strike: float
    expiry: pd.Timestamp
    bid: float
    ask: float
    delta: Optional[float] = None    # per $1 move in the underlying
    gamma: Optional[float] = None    # change in delta per $1 move
    theta: Optional[float] = None    # $ per calendar day (negative)
    vega: Optional[float] = None     # $ per 1 volatility point
    iv: Optional[float] = None       # 0.20 = 20%
    open_interest: Optional[float] = None

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


# ---- Black-Scholes ---------------------------------------------------------
def _ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def bs_price(spot: float, strike: float, t_years: float, vol: float, rate: float, right: str) -> float:
    if t_years <= 0 or vol <= 0:
        return max(0.0, spot - strike if right == "CALL" else strike - spot)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t_years) / (vol * math.sqrt(t_years))
    d2 = d1 - vol * math.sqrt(t_years)
    if right == "CALL":
        return spot * _ncdf(d1) - strike * math.exp(-rate * t_years) * _ncdf(d2)
    return strike * math.exp(-rate * t_years) * _ncdf(-d2) - spot * _ncdf(-d1)


def bs_greeks(spot: float, strike: float, t_years: float, vol: float, rate: float, right: str) -> dict:
    t = max(t_years, 1e-6)
    vol = max(vol, 1e-4)
    sq = vol * math.sqrt(t)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t) / sq
    d2 = d1 - sq
    disc = strike * math.exp(-rate * t)
    decay = -spot * _npdf(d1) * vol / (2 * math.sqrt(t))
    if right == "CALL":
        delta, theta = _ncdf(d1), decay - rate * disc * _ncdf(d2)
    else:
        delta, theta = _ncdf(d1) - 1, decay + rate * disc * _ncdf(-d2)
    return dict(delta=delta, gamma=_npdf(d1) / (spot * sq), theta=theta / 365,
                vega=spot * _npdf(d1) * math.sqrt(t) / 100)


def implied_vol(price: float, spot: float, strike: float, t_years: float, rate: float, right: str) -> Optional[float]:
    lo, hi = 0.01, 5.0
    if not (bs_price(spot, strike, t_years, lo, rate, right) <= price <= bs_price(spot, strike, t_years, hi, rate, right)):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs_price(spot, strike, t_years, mid, rate, right) < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def fill_greeks(q: Quote, spot: float, now: pd.Timestamp, cfg: Config) -> bool:
    """Compute any greeks the data feed didn't supply. False if impossible."""
    if None not in (q.delta, q.gamma, q.theta, q.vega, q.iv):
        return True
    t = max((q.expiry - now).total_seconds(), 60) / YEAR_SECONDS
    if q.iv is None:
        q.iv = implied_vol(q.mid, spot, q.strike, t, cfg.risk_free_rate, q.right)
        if q.iv is None:
            return False
    g = bs_greeks(spot, q.strike, t, q.iv, cfg.risk_free_rate, q.right)
    for k, v in g.items():
        if getattr(q, k) is None:
            setattr(q, k, v)
    return True


class VarClock:
    """Time to expiry measured the way the market prices it: in units of
    variance, not clock hours. Calibrated from the price history itself:
      * how much of a day's variance happens overnight vs in the session
      * how the session's variance is spread across the day (busy open and
        close, quiet midday)
    Plain calendar time treats a quiet overnight hour like a busy trading
    hour, which makes 0-5 day options look far too cheap during the session."""

    def __init__(self, df: pd.DataFrame):
        r = np.log(df["close"]).diff().values
        day = df.index.normalize().values
        first = np.r_[True, day[1:] != day[:-1]]
        minute = np.clip((df.index.hour * 60 + df.index.minute - 570).values, 0, 389)
        ok = ~np.isnan(r)
        overnight = float(np.mean(r[first & ok] ** 2)) if (first & ok).any() else 0.0
        prof = np.zeros(390)
        cnt = np.zeros(390)
        np.add.at(prof, minute[~first & ok], r[~first & ok] ** 2)
        np.add.at(cnt, minute[~first & ok], 1)
        prof = pd.Series(prof / np.maximum(cnt, 1)).rolling(15, center=True, min_periods=1).mean().values
        session = float(prof.sum()) or 1e-12
        self.overnight_share = overnight / (overnight + session)
        self.cum = np.r_[0.0, np.cumsum(prof) / session]            # share of session variance elapsed by minute k

    def years(self, now: pd.Timestamp, expiry: pd.Timestamp) -> float:
        m = int(min(max(now.hour * 60 + now.minute - 570, 0), 390))
        days = (1 - self.overnight_share) * (1 - self.cum[m])       # rest of today's session
        days += int(np.busday_count(now.date(), expiry.date()))     # each later trading day, overnight included
        return max(days, 1e-6) / 252


# ---- scoring ---------------------------------------------------------------
def expected_move(atr: float, cfg: Config) -> float:
    """Typical $ move of the underlying over the expected hold."""
    return atr * math.sqrt(cfg.greeks_expected_hold_minutes / cfg.bar_minutes)


def realized_vol(bars: pd.DataFrame, days: int = 5) -> float:
    """Recent actual volatility of the underlying, annualised, from 1-minute
    bars over the last `days` sessions (overnight gaps included)."""
    per_day = bars.groupby(bars.index.normalize()).size().median()
    r = np.log(bars["close"]).diff().iloc[-int(days * per_day):]
    return float(r.std() * math.sqrt(252 * per_day))


def richness(q: Quote, spot: float, now: pd.Timestamp, rv: float, clock, cfg: Config) -> Optional[Tuple[float, float]]:
    """How expensive an option is against recent actual volatility.
    Returns (ratio, overpayment): ratio = the volatility its price implies
    divided by recent actual volatility, both on the variance clock; and the
    dollars per share paid above a fair price (fair = actual volatility x
    cfg.iv_fair_ratio). None if it cannot be worked out."""
    if not rv or rv <= 0 or clock is None:
        return None
    t = clock.years(now, q.expiry)
    iv = implied_vol(q.mid, spot, q.strike, t, cfg.risk_free_rate, q.right)
    if iv is None:
        return None
    fair = bs_price(spot, q.strike, t, rv * cfg.iv_fair_ratio, cfg.risk_free_rate, q.right)
    return iv / rv, max(0.0, q.mid - fair)


def evaluate_contract(q: Quote, move: float, median_iv: float, now: pd.Timestamp, cfg: Config,
                      rich: Optional[Tuple[float, float]] = None) -> Optional[dict]:
    """Greek-based score for one contract, or None if a filter rejects it."""
    if q.bid <= 0 or q.ask <= 0:
        return None
    delta = abs(q.delta)
    spread = q.ask - q.bid
    theta_cost = abs(q.theta) * cfg.greeks_expected_hold_minutes / 390      # share of one trading day
    if not cfg.min_delta <= delta <= cfg.max_delta:
        return None
    if spread / q.mid > cfg.max_spread_pct:
        return None
    if theta_cost / q.ask > cfg.max_theta_burn_pct:
        return None
    if q.open_interest is not None and q.open_interest < cfg.min_open_interest:
        return None
    if rich is not None and cfg.iv_check and rich[0] > cfg.max_iv_to_realized:
        return None                                   # priced far above what recent volatility justifies
    convexity = 0.5 * q.gamma * move * move
    iv_overpay = q.vega * max(0.0, q.iv - median_iv) * 100 * cfg.greeks_iv_weight
    costs = theta_cost + spread + iv_overpay
    if rich is not None and cfg.iv_check:
        costs += rich[1] * cfg.iv_richness_weight
    reward, loss = delta * move + convexity - costs, max(delta * move - convexity, 0.0) + costs
    score = reward / loss - cfg.greeks_delta_pull * abs(delta - cfg.target_delta)
    dte = (q.expiry.normalize() - now.normalize()).days
    return dict(opt_score=round(score, 3), opt_reward_risk=round(reward / loss, 3), opt_delta=round(delta, 3),
                opt_gamma=round(q.gamma, 4), opt_theta_burn_pct=round(100 * theta_cost / q.ask, 2),
                opt_vega=round(q.vega, 4), opt_iv=round(q.iv, 4),
                opt_iv_vs_peers=round(q.iv / median_iv - 1, 3) if median_iv else 0.0,
                opt_spread_pct=round(100 * spread / q.mid, 2), opt_dte=int(dte),
                opt_iv_to_realized=round(rich[0], 3) if rich is not None else None)


def choose(quotes: List[Quote], spot: float, move: float, now: pd.Timestamp, cfg: Config,
           rv: float = None, clock=None) -> Optional[Tuple[Quote, dict]]:
    """Best contract by greek score, with its details. With `rv` (recent
    actual volatility) and `clock` (a VarClock), each contract's price is
    also checked against what that volatility says it should cost."""
    usable = [q for q in quotes if q.bid > 0 and q.ask > 0 and fill_greeks(q, spot, now, cfg)]
    best = None
    for expiry in {q.expiry for q in usable}:
        group = [q for q in usable if q.expiry == expiry]
        median_iv = float(np.median([q.iv for q in group]))
        for q in group:
            d = evaluate_contract(q, move, median_iv, now, cfg, richness(q, spot, now, rv, clock, cfg))
            if d and (best is None or d["opt_score"] > best[1]["opt_score"]):
                best = (q, d)
    return best


def describe(q: Quote, d: dict) -> str:
    return (f"{q.symbol}: delta {d['opt_delta']:.2f}, gamma {d['opt_gamma']:.3f}, theta burn "
            f"{d['opt_theta_burn_pct']:.1f}% of premium, vega {d['opt_vega']:.3f}, IV {100 * d['opt_iv']:.1f}% "
            f"({100 * d['opt_iv_vs_peers']:+.0f}% vs peers), spread {d['opt_spread_pct']:.1f}%, "
            f"{d['opt_dte']} DTE, reward/risk {d['opt_reward_risk']:.2f}")
