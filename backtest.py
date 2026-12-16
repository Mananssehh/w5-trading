"""Backtester.

    python backtest.py --csv SPY_1min.csv --symbol SPY
    python backtest.py --synthetic             # smoke test on made-up data

CSV columns: timestamp, open, high, low, close, volume (1-minute bars, or
whatever cfg.bar_minutes is; exchange-local or tz-aware timestamps).

Option prices are MODELLED with Black-Scholes from the underlying's realised
volatility, because historical option quotes are not free. Real fills, IV
moves and spreads will differ, so treat results as a rough guide only.
Decisions are made on a bar's close and filled at the next bar's open.
Every trade is closed the same day.
"""
import argparse
import math
from typing import List, Optional

import numpy as np
import pandas as pd

import adaptive
import contracts
import direction
import journal
from config import Config
from contracts import Quote, VarClock, bs_greeks, bs_price
from mtf import HTFTimeline, LevelBook
from quant import add_quant
from signals import add_indicators, composite, evaluate
from strategy import Position, clues_against, confidence_budget, dynamic_check, edge_ratio, entry_signal, ladder_due, manage_exit, plan_exit, plan_trade, exit_signal, in_entry_window, position_size


def synthetic_bars(days: int = 30, seed: int = 7, bar_minutes: int = 1) -> pd.DataFrame:
    """Regime-switching random walk. Only for checking that the code runs."""
    rng = np.random.default_rng(seed)
    per_day = 390 // bar_minutes
    k_scale = math.sqrt(bar_minutes / 5)
    dates = pd.bdate_range("2025-01-06", periods=days)
    rows, price, drift = [], 500.0, 0.0
    for d in dates:
        price *= math.exp(rng.normal(0, 0.003))  # overnight gap
        for k in range(per_day):
            if rng.random() < 0.02 * bar_minutes:
                drift = rng.choice([-1, 0, 1]) * 0.00012 * bar_minutes / 5
            u = 1.6 - 1.2 * math.sin(math.pi * k / (per_day - 1))  # busier open/close
            ret = drift + rng.normal(0, 0.0009 * u * k_scale)
            o = price
            c = o * math.exp(ret)
            hi = max(o, c) * (1 + abs(rng.normal(0, 0.0004 * u * k_scale)))
            lo = min(o, c) * (1 - abs(rng.normal(0, 0.0004 * u * k_scale)))
            vol = int(rng.lognormal(10, 0.4) * u * (1 + 40 * abs(ret) / k_scale))
            rows.append((d + pd.Timedelta(hours=9, minutes=30 + bar_minutes * k), o, hi, lo, c, vol))
            price = c
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"]).set_index("timestamp")


def run_backtest(bars: pd.DataFrame, cfg: Config, symbol: str = "TEST", verbose: bool = False,
                 adapt: bool = False, cache: dict = None, pair: pd.DataFrame = None):
    """adapt=True re-learns the weights every cfg.adapt_every_days from the
    trades made so far (walk-forward), exactly as the live bot does."""
    bars = bars.between_time("09:30", "15:59")
    df = add_indicators(bars, cfg) if cache else add_quant(add_indicators(bars, cfg), cfg, pair)
    if cache:                                   # signals precomputed by optimize.py
        timeline = cache["timeline"]
        timeline.cfg = cfg
    else:
        timeline = HTFTimeline(bars, cfg) if cfg.confirm_timeframes else None
    bar_td = pd.Timedelta(minutes=cfg.bar_minutes)
    dynamic, planned = cfg.exit_mode == "dynamic", cfg.exit_mode == "plan"
    if cache and cache.get("pred") is not None:           # model predictions made in advance (optimize.py)
        dm = direction.CachedPredictions(*cache["pred"], cfg.model_quantile)
    else:
        dm = None if (cache and cache.get("override") is not None) else direction.load(cfg)
    book = LevelBook(bars, cfg) if (dynamic or planned) else None
    step = cfg.strike_steps.get(symbol, cfg.strike_step)

    per_day = df.groupby(df.index.normalize()).size().median()
    rv = np.log(df["close"]).diff().rolling(int(5 * per_day), min_periods=100).std() * math.sqrt(252 * per_day)
    iv = (rv * cfg.iv_multiplier).clip(lower=0.08).bfill().values
    days = df.index.normalize()
    last_of_day = np.r_[days[1:] != days[:-1], True]
    O, H, L, C = (df[k].values for k in ("open", "high", "low", "close"))
    ATR = df["atr"].values
    clock = VarClock(df)        # option time in variance units (see contracts.VarClock)

    def chain(spot, i, t, right):
        """Modelled option chain: several strikes x every expiry in the DTE range."""
        out = []
        atm = round(spot / step) * step
        for d in range(cfg.min_dte, cfg.max_dte + 1):
            expiry = (t.normalize() + pd.offsets.BDay(d) if d else t.normalize()) + pd.Timedelta(hours=16)
            if expiry <= t:
                continue
            yrs = clock.years(t, expiry)
            for k in range(-cfg.strikes_each_side, cfg.strikes_each_side + 1):
                strike = atm + k * step
                p = bs_price(spot, strike, yrs, iv[i], cfg.risk_free_rate, right)
                g = bs_greeks(spot, strike, yrs, iv[i], cfg.risk_free_rate, right)
                g["theta"] *= 365 / 252       # per trading day on the variance clock
                out.append(Quote(f"{symbol} {expiry.date()} {strike:g}{right[0]}", right, strike, expiry,
                                 p * (1 - cfg.slippage_pct), p * (1 + cfg.slippage_pct), iv=float(iv[i]), **g))
        return out

    equity = cfg.start_equity
    pos: Optional[Position] = None
    pending: Optional[tuple] = None          # ("BUY", right) or ("SELL", reason)
    trades: List[dict] = []
    curve = []
    day, day_start_equity = None, equity
    last_exit = pd.Timestamp("1990-01-01")
    risk_today = 0.0
    warmup = max(cfg.lookback_bars, 60)
    clue_recs: List[dict] = []
    tracker = journal.ClueTracker(cfg.clue_followup_minutes, clue_recs.append)
    last_learn, updates = None, []

    def price_at(spot, i, p: Position, t):
        yrs = clock.years(t, p.expiry) if t < p.expiry else 0.0
        return bs_price(spot, p.strike, yrs, iv[i], cfg.risk_free_rate, p.right)

    def close(t, raw_price, reason):
        nonlocal equity, pos, last_exit
        fill = max(raw_price * (1 - cfg.slippage_pct), 0.01)
        rec = journal.trade_record(pos, fill, t, reason, cfg.commission_per_contract)
        pnl = rec["pnl"]
        equity += pnl
        trades.append(rec)
        if verbose:
            print(f"{t}  SELL {pos.right} {pos.strike:g}  {fill:.2f}  pnl {pnl:+.0f}  ({reason})")
        pos, last_exit = None, t

    for i in range(warmup, len(df)):
        t_open = df.index[i]
        now = t_open + bar_td                 # this bar's close time
        if days[i] != day:
            day, day_start_equity, risk_today = days[i], equity, 0.0
            last_learn = last_learn or day
            if adapt and (day - last_learn).days >= cfg.adapt_every_days:
                new = adaptive.learn(pd.DataFrame(trades), pd.DataFrame(clue_recs), cfg, t_open)
                last_learn = day
                if new:
                    cfg.learned = new
                    updates.append(new)
                    if verbose:
                        print(f"{t_open}  weights re-learned from {new['trades_used']} trades")
            if pending and pending[0] == "BUY":
                pending = None                # never carry an entry overnight

        # 1) fill orders decided on the previous bar, at this bar's open
        if pending:
            kind, arg, feats, ctx = pending
            pending = None
            if kind == "SELL" and pos:
                close(t_open, price_at(O[i], i, pos, t_open), arg)
            elif kind == "BUY" and pos is None:
                rv_now = float(rv.values[i]) if rv.values[i] == rv.values[i] else None
                picked = contracts.choose(chain(O[i], i, t_open, arg), O[i],
                                          contracts.expected_move(ATR[i - 1], cfg), t_open, cfg, rv_now, clock)
                edge = None
                if picked and cfg.edge_filter and ctx.get("exp_move") is not None:      # is the forecast worth the cost?
                    edge = edge_ratio(1 if arg == "CALL" else -1, ctx["exp_move"], picked[1]["opt_delta"],
                                      picked[1]["opt_gamma"], picked[0].bid, picked[0].ask,
                                      picked[1]["opt_theta_burn_pct"], cfg)
                    if edge < cfg.min_edge_ratio:
                        picked = None
                if picked:
                    q, greek_info = picked
                    prem = q.ask
                    d = 1 if arg == "CALL" else -1
                    unit, levels = book.at(t_open) if book else (None, [])
                    plan, tp, budget = None, None, 1.0
                    if planned and unit:                  # scalp or longer trade, target, stop and budget
                        tp = plan_trade(d, O[i], unit, ctx["htf"], cfg, ctx["setup"], greek_info["opt_delta"],
                                        greek_info["opt_gamma"], prem)
                        if cfg.sizing_mode == "confidence":
                            tp["budget"] = ctx["budget"]
                        budget, planned_loss = tp["budget"], greek_info["opt_delta"] * abs(O[i] - tp["stop"])
                    else:
                        plan = plan_exit(d, O[i], unit, levels, cfg) if (dynamic and unit) else None
                        planned_loss = greek_info["opt_delta"] * abs(O[i] - plan[1]) if plan else None
                    qty = 0 if (planned and not tp) else position_size(equity, prem, cfg, planned_loss, budget)
                    risk = qty * (planned_loss or prem * cfg.stop_loss_pct) * 100
                    if not cfg.fixed_contracts and risk_today + risk > cfg.max_daily_risk_pct * equity:
                        qty = 0                               # today's risk budget is used up
                    if qty > 0 and prem >= 0.05:
                        pos = Position(symbol, q.symbol, arg, q.strike, q.expiry, qty, prem, t_open, prem,
                                       trough_price=prem, features={**feats, **greek_info}, qty0=qty,
                                       setup=ctx["setup"], delta=greek_info["opt_delta"], gamma=greek_info["opt_gamma"])
                        risk_today += risk
                        if edge is not None:
                            pos.features["edge_ratio"] = round(edge, 2)
                        if tp:
                            pos.entry_under, pos.unit, pos.mode = O[i], unit, tp["mode"]
                            pos.target_px, pos.stop_px, pos.target_tf = tp["target"], tp["stop"], tp["target_tf"]
                            pos.features.update(mode0=tp["mode"], agreement=tp["agreement"], budget=tp["budget"],
                                                potential=tp["potential"])
                        if dynamic:
                            if unit:
                                pos.entry_under, pos.unit = O[i], unit
                                pos.target_px, pos.stop_px = plan
                                pos.features["plan_target_atr"] = max(cfg.dyn_target_atr, 0.0) and round(abs(pos.target_px - O[i]) / unit, 2)
                                pos.features["plan_stop_atr"] = round(abs(pos.stop_px - O[i]) / unit, 2)
                    if verbose:
                        print(f"{t_open}  BUY  {qty} x {pos.contract}  {prem:.2f}")

        # 2) hard stop / target can trigger inside the bar
        if pos:
            worst = price_at(L[i] if pos.direction == 1 else H[i], i, pos, now)
            best = price_at(H[i] if pos.direction == 1 else L[i], i, pos, now)
            stop_px = pos.entry_price * (1 - cfg.stop_loss_pct)
            tgt_px = pos.entry_price * (1 + cfg.take_profit_pct)
            if worst <= stop_px:          # assume the stop is hit first (conservative)
                close(now, min(stop_px, price_at(O[i], i, pos, t_open)), "stop loss")
            elif (dynamic or planned) and pos.unit:
                hit = dynamic_check(pos, L[i], H[i], cfg)
                if hit:                       # fill at the level, or at the open if price gapped through it
                    lvl, d = hit[1], pos.direction
                    gap = (O[i] - lvl) * d
                    fill_at = O[i] if (gap < 0 if "stop" in hit[0] else gap > 0) else lvl
                    close(now, price_at(fill_at, i, pos, now), hit[0])
            elif not (dynamic or planned) and best >= tgt_px:
                close(now, max(tgt_px, price_at(O[i], i, pos, t_open)), "take profit")

        # 3) decide on the close of this bar
        if pos and last_of_day[i]:
            close(now, price_at(C[i], i, pos, now), "end-of-day flatten")
        elif pos or not last_of_day[i]:
            if cache:
                snap = cache["snaps"][i]
                snap.score = composite(snap.components, adaptive.component_weights(cfg, cfg.bar_minutes))
            else:
                snap = evaluate(df.iloc[: i + 1], cfg)
            htf = timeline.at(now) if timeline else None
            tracker.update(symbol, now, C[i])
            if pos:
                tracker.add(symbol, now, pos.direction, C[i], snap.atr, clues_against(pos.direction, snap, htf))
                px = price_at(C[i], i, pos, now)
                pos.peak_price = max(pos.peak_price, px)
                pos.trough_price = min(pos.trough_price, px)
                manage_exit(pos, snap, htf, C[i], cfg, dm, now)
                sell_qty, reached = ladder_due(pos, px, cfg)       # longer trade: sell a quarter at +25/+50/+75%
                if sell_qty:
                    pos.realized += sell_qty * max(px * (1 - cfg.slippage_pct), 0.01)
                    pos.qty, pos.ladder_done = pos.qty - sell_qty, reached
                reason = exit_signal(pos, snap, px, now, cfg, htf)
                if reason:
                    pending = ("SELL", reason, None, None)
            else:
                halted = not cfg.fixed_contracts and equity <= day_start_equity * (1 - cfg.daily_loss_limit_pct)
                cooled = now - last_exit >= pd.Timedelta(minutes=cfg.cooldown_minutes)
                if not halted and cooled and in_entry_window(now, cfg):
                    if cache and cache.get("override") is not None:   # research: entries from an outside model
                        right = {1: "CALL", -1: "PUT"}.get(cache["override"].get(t_open))
                        sig = (right, "model") if right else None
                    else:
                        sig = entry_signal(snap, cfg, htf, now, dm)
                    if sig:
                        right, setup = sig
                        pending = ("BUY", right, {**journal.build_features(symbol, right, snap, htf, now, cfg),
                                                   **journal.vote_features(dm, right)},
                                   {"setup": setup, "htf": htf,
                                    "exp_move": dm.expected_move(snap, htf, now) if dm is not None else None,
                                    "budget": confidence_budget(1 if right == "CALL" else -1, setup, snap, htf, cfg, dm, now)})

        mark = equity + ((pos.realized + price_at(C[i], i, pos, now) * pos.qty - pos.entry_price * pos.qty0) * 100
                         if pos else 0)
        curve.append((now, mark))

    run_backtest.clues, run_backtest.updates = pd.DataFrame(clue_recs), updates
    return pd.DataFrame(trades), pd.Series(dict(curve))


def report(trades: pd.DataFrame, curve: pd.Series, cfg: Config) -> None:
    if trades.empty:
        print("No trades. Loosen entry_threshold / min_agreeing_signals / htf_min_score in config.py.")
        return
    wins, losses = trades[trades.pnl > 0], trades[trades.pnl <= 0]
    dd = (curve / curve.cummax() - 1).min()
    pf = wins.pnl.sum() / abs(losses.pnl.sum()) if len(losses) and losses.pnl.sum() else float("inf")
    print(f"Trades          {len(trades)}  ({(trades.right == 'CALL').sum()} calls, {(trades.right == 'PUT').sum()} puts)")
    print(f"Win rate        {100 * len(wins) / len(trades):.1f}%")
    print(f"Avg win / loss  {wins.pnl.mean() if len(wins) else 0:+.0f} / {losses.pnl.mean() if len(losses) else 0:+.0f}")
    print(f"Profit factor   {pf:.2f}")
    print(f"Net P&L         {trades.pnl.sum():+,.0f}  ({100 * trades.pnl.sum() / cfg.start_equity:+.1f}%)")
    print(f"Max drawdown    {100 * dd:.1f}%")
    print(f"Hold time       median {trades.minutes.median():.0f} min, max {trades.minutes.max()} min")
    print("\nExits by reason:")
    print(trades.groupby("reason_type").pnl.agg(["count", "sum", "mean"]).round(0).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--days", type=int, default=30, help="synthetic days")
    ap.add_argument("--symbol", default="TEST", help="SPY, QQQ or SPX (sets strike spacing)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default="trades.csv")
    ap.add_argument("--append", action="store_true", help="add to the journal instead of replacing it")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--adaptive", action="store_true", help="re-learn weights every 2 weeks during the test")
    ap.add_argument("--weights", help="start from a learned_weights.json file")
    a = ap.parse_args()
    cfg = Config()
    if a.csv:
        bars = pd.read_csv(a.csv, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
        if bars.index.tz is not None:
            bars.index = bars.index.tz_convert("America/New_York").tz_localize(None)
    elif a.synthetic:
        bars = synthetic_bars(days=a.days, seed=a.seed, bar_minutes=cfg.bar_minutes)
    else:
        ap.error("pass --csv FILE or --synthetic")
    if a.weights:
        adaptive.load(cfg, a.weights)
    trades, curve = run_backtest(bars, cfg, a.symbol, a.verbose, adapt=a.adaptive)
    report(trades, curve, cfg)
    if a.adaptive:
        print(f"\nWeights were re-learned {len(run_backtest.updates)} times.")
        print(adaptive.describe(cfg))
    if not trades.empty:
        trades.to_csv(a.out, index=False)
        path = f"{journal.BACKTEST_DIR}/trades.jsonl"
        import os
        os.makedirs(journal.BACKTEST_DIR, exist_ok=True)
        trades.to_json(path, orient="records", lines=True, mode="a" if a.append else "w")
        run_backtest.clues.to_json(f"{journal.BACKTEST_DIR}/clues.jsonl", orient="records", lines=True,
                                   mode="a" if a.append else "w")
        print(f"\nTrade log saved to {a.out}; journal for model training at {path}")
