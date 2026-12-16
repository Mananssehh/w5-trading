"""Entry, exit and sizing rules. Shared by the backtester and the live bot so
both trade exactly the same logic. Day trades only: every position is closed
before the session ends. The 120-minute hold is a suggestion (alert), not a rule,
unless cfg.enforce_hold_limit is switched on."""
import math
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

import adaptive
from config import Config
from mtf import HTFContext, tf_label
from signals import Snapshot
from number_signal import market_pressure, pressure_word

SESSION_CLOSE = pd.Timedelta(hours=16)


@dataclass
class Position:
    underlying: str
    contract: str          # option symbol
    right: str             # "CALL" or "PUT"
    strike: float
    expiry: pd.Timestamp
    qty: int
    entry_price: float     # premium per share
    entry_time: pd.Timestamp
    peak_price: float
    bars_held: int = 0
    trough_price: float = 0.0   # lowest premium seen (for the journal)
    hold_alerted: bool = False
    reversal_alerted: bool = False
    # dynamic exit plan, on the underlying's price
    entry_under: float = 0.0
    unit: float = 0.0           # 15-minute ATR at entry
    target_px: float = 0.0
    stop_px: float = 0.0
    extensions: int = 0
    can_extend: bool = False
    best_under: float = 0.0     # best underlying price since entry (for the trailing stop)
    rev_count: int = 0          # bars in a row the model has pointed against the trade
    # trade plan (exit_mode = "plan")
    mode: str = "scalp"         # "scalp" (short-term) or "runner" (kept open, scaled out)
    setup: str = ""             # what triggered the entry: "model", "rsi_scalp" or "rules"
    rsi_alerted: bool = False   # take-profit alert already given for the current stretch
    cont_ok: bool = False       # enough continuation signs right now to keep the trade open
    pressure: float = 0.0       # the trade number (smoothed): + continuation, - reversal
    pressure_peak: float = -100.0
    pressure_set: bool = False
    cont_target: float = 0.0    # where the target moves if the trade is kept open
    cont_tf: int = 0
    qty0: int = 0               # contracts bought; qty is what is still open
    realized: float = 0.0       # premium collected from partial sales (sum of qty x price)
    ladder_done: int = 0        # scale-out steps already sold
    target_tf: int = 0          # timeframe whose Bollinger band is the target (0 = fixed ATR target)
    exit_flag: str = ""         # reason to sell found at the last bar close
    delta: float = 0.5          # contract's greeks at entry, for estimating potential gain
    gamma: float = 0.0
    scale: float = 1.0          # option underlying / signal underlying (10 for SPX read from SPY)
    stop_order_id: str = ""     # the broker-side safety stop order (bot.py), if one is resting
    features: dict = field(default_factory=dict)   # signal readings at entry

    @property
    def direction(self) -> int:
        return 1 if self.right == "CALL" else -1


def clues_against(direction: int, snap: Snapshot, htf: Optional[HTFContext]) -> list:
    """Reversal warnings against a position, from every timeframe."""
    clues = list(snap.bearish_reversal if direction == 1 else snap.bullish_reversal)
    if htf is not None:
        clues += htf.against(direction)
    return clues


def clue_score(clues: list, cfg: Config) -> float:
    """Each warning counts 1.0 by default; learned weights raise or lower it."""
    return sum(adaptive.clue_weight(cfg, c) for c in clues)


def plan_exit(direction: int, price: float, unit: float, levels: list, cfg: Config):
    """Per-trade (target, stop) on the underlying. With levels on: the target
    sits just before the next resistance (support for puts) and the stop just
    beyond the nearest level behind the trade, both kept within sane bounds."""
    t_dist, s_dist = cfg.dyn_target_atr * unit, cfg.dyn_stop_atr * unit
    if cfg.dyn_target_atr <= 0:                      # no target: ride the move
        return price + direction * 1e6 * unit, price - direction * s_dist
    if cfg.dyn_use_levels and levels:
        buf = cfg.dyn_level_buffer_atr * unit
        ahead = sorted((lv - price) * direction for lv in levels if (lv - price) * direction > 0)
        behind = sorted((price - lv) * direction for lv in levels if (price - lv) * direction > 0)
        lo_t, hi_t = 0.5 * cfg.dyn_target_atr * unit, 1.5 * cfg.dyn_target_atr * unit
        usable = [d - buf for d in ahead if d - buf >= lo_t]
        if usable:
            t_dist = min(usable[0], hi_t)
        if behind:
            s_dist = min(max(behind[0] + buf, 0.6 * s_dist), s_dist)
    return price + direction * t_dist, price - direction * s_dist


def manage_exit(pos: Position, snap: Snapshot, htf: Optional[HTFContext], price: float, cfg: Config,
                model=None, now=None) -> list:
    """Once per bar: adjust the trade's stop/target from the signals.
    Returns notes describing any change (for alerts)."""
    if cfg.exit_mode == "plan":
        return manage_plan(pos, snap, htf, price, cfg) if pos.unit else []
    notes, d = [], pos.direction
    warned = reversal_warning(d, snap, htf, cfg)
    if cfg.model_reversal_exit and model is not None:       # count bars in a row the model points against us
        against = model.reversal(d, snap, htf, now, cfg.model_reversal_quantile)
        if cfg.reversal_needs_warning:
            against = against and warned
        pos.rev_count = pos.rev_count + 1 if against else 0
    if cfg.exit_mode != "dynamic" or not pos.unit:
        return notes
    if cfg.dyn_trail_atr > 0:                               # trailing stop behind the best price so far
        pos.best_under = price if not pos.best_under else (max(pos.best_under, price) if d == 1 else min(pos.best_under, price))
        trail = pos.best_under - d * cfg.dyn_trail_atr * pos.unit
        if (trail - pos.stop_px) * d > 0:
            pos.stop_px = trail
    if warned and cfg.dyn_tighten_on_reversal:
        in_profit = (price - pos.entry_under) * d >= 0.5 * pos.unit
        new_stop = price - d * (cfg.dyn_lock_atr if in_profit else cfg.dyn_tight_atr) * pos.unit
        if (new_stop - pos.stop_px) * d > 0:
            pos.stop_px = new_stop
            notes.append(f"reversal warning: stop tightened to {new_stop:.2f}" + (" (locking gain)" if in_profit else ""))
    # may the target be extended if price gets there before the next bar closes?
    trend_ok = snap.score * d > 0 and (htf is None or htf.score * d >= cfg.htf_min_score)
    pos.can_extend = bool(cfg.dyn_extend_on_strength and not warned and trend_ok
                          and pos.extensions < cfg.dyn_max_extensions)
    return notes


def dynamic_check(pos: Position, low: float, high: float, cfg: Config):
    """Has the underlying hit this trade's stop or target? low/high are the
    price range to test (the same number twice for a single live price).
    Returns ("dynamic stop" | "dynamic target", level) or None. A target hit
    while the trend still agrees is extended instead of sold."""
    if cfg.exit_mode == "plan":
        return plan_check(pos, low, high, cfg)
    d = pos.direction
    worst, best = (low, high) if d == 1 else (high, low)
    if (worst - pos.stop_px) * d <= 0:
        return "dynamic stop", pos.stop_px
    while (best - pos.target_px) * d >= 0:
        if not pos.can_extend:
            return "dynamic target", pos.target_px
        pos.stop_px = pos.target_px - d * cfg.dyn_lock_atr * pos.unit      # lock the gain
        pos.target_px += d * cfg.dyn_extend_atr * pos.unit
        pos.extensions += 1
        pos.can_extend = pos.extensions < cfg.dyn_max_extensions
    return None


# --------------------------------------------------------------------------
# Trade plan: short scalps, with a longer scaled-out trade when the bigger
# picture agrees (exit_mode = "plan")
# --------------------------------------------------------------------------
FAR = 1e6


def trend_agreement(direction: int, htf: Optional[HTFContext]) -> int:
    """How many of the larger timeframes (5m, 15m, daily) trend with the trade."""
    if htf is None:
        return 0
    return sum(1 for s in htf.snaps.values() if s.components.get("trend", 0.0) * direction > 0)


def budget_multiplier(direction: int, htf: Optional[HTFContext], cfg: Config) -> float:
    """More timeframes agreeing = higher confidence = bigger budget."""
    return cfg.budget_by_agreement.get(trend_agreement(direction, htf), 1.0)


def tf_clues(direction: int, htf: Optional[HTFContext], tf: int) -> list:
    s = htf.snaps.get(tf) if htf is not None else None
    if s is None:
        return []
    return list(s.bearish_reversal if direction == 1 else s.bullish_reversal)


def tf_reversal(direction: int, htf: Optional[HTFContext], tf: int, cfg: Config) -> bool:
    """Enough reversal signs against the trade on one particular timeframe."""
    return clue_score(tf_clues(direction, htf, tf), cfg) >= cfg.tf_reversal_min


def band_ahead(direction: int, htf: Optional[HTFContext], tf: int) -> Optional[float]:
    """The Bollinger band a trade is heading for: upper for calls, lower for puts."""
    s = htf.snaps.get(tf) if htf is not None else None
    v = s.extras.get("bb_upper" if direction == 1 else "bb_lower") if s is not None else None
    return v if v is not None and v == v else None


def potential_gain(direction: int, price: float, htf: Optional[HTFContext], delta: float, gamma: float,
                   premium: float, scale: float = 1.0) -> float:
    """Rough gain on the option (1.5 = +150%) if price reaches the band ahead
    on the largest timeframe whose trend agrees with the trade (daily if it
    agrees, otherwise 15m). Zero if neither agrees."""
    if htf is None or premium <= 0:
        return 0.0
    for tf in sorted(htf.snaps, reverse=True):
        if tf < 15 or htf.snaps[tf].components.get("trend", 0.0) * direction <= 0:
            continue
        band = band_ahead(direction, htf, tf)
        if band is None:
            continue
        m = max(0.0, (band - price) * direction) * scale
        return (abs(delta) * m + 0.5 * gamma * m * m) / premium
    return 0.0


def runner_eligible(direction: int, price: float, htf: Optional[HTFContext], cfg: Config, delta: float, gamma: float,
                    premium: float, scale: float = 1.0) -> bool:
    """May this trade be kept open longer? Needs the larger timeframes to
    agree, no reversal on the runner's timeframe, and 150%+ potential."""
    return (trend_agreement(direction, htf) >= cfg.runner_min_agreement
            and not tf_reversal(direction, htf, cfg.runner_reversal_tf, cfg)
            and potential_gain(direction, price, htf, delta, gamma, premium, scale) >= cfg.runner_min_potential)


def edge_ratio(direction: int, expected_move: float, delta: float, gamma: float, bid: float, ask: float,
               theta_burn_pct: float, cfg: Config, scale: float = 1.0) -> float:
    """Expected gain on the option from the model's forecast move, divided by
    what the trade costs (the spread, time decay over the expected hold, and
    fees). Above 1 = the forecast edge is bigger than the cost."""
    m = expected_move * cfg.forecast_shrink * direction * scale
    gain = abs(delta) * m + (0.5 * gamma * m * m if m > 0 else 0.0)
    cost = (ask - bid) + ask * theta_burn_pct / 100 + 2 * cfg.commission_per_contract / 100
    return gain / cost if cost > 0 else 0.0


def confidence_budget(direction: int, setup: str, snap: Snapshot, htf: Optional[HTFContext], cfg: Config,
                      model=None, now=None) -> float:
    """Budget multiplier from how strong the model's reading is, reduced
    when volatility is unusually high. RSI scalps get a fixed smaller size."""
    if setup == "rsi_scalp" or model is None:
        b = cfg.rsi_scalp_budget if setup == "rsi_scalp" else 1.0
    else:
        q = model.confidence(direction, snap, htf, now)
        levels = sorted(cfg.budget_by_confidence.items())                 # rarest first
        b = next((mult for level, mult in levels if q <= level), min(cfg.budget_by_confidence.values()))
    vol = snap.extras.get("q_volreg")
    if vol is not None and vol == vol and vol >= cfg.high_vol_level:
        b *= cfg.high_vol_budget
    return b


def plan_trade(direction: int, price: float, unit: float, htf: Optional[HTFContext], cfg: Config, setup: str,
               delta: float, gamma: float, premium: float, scale: float = 1.0) -> dict:
    """The plan for a new trade: mode, stop, target and budget."""
    agree = trend_agreement(direction, htf)
    pot = potential_gain(direction, price, htf, delta, gamma, premium, scale)
    out = {"agreement": agree, "budget": cfg.budget_by_agreement.get(agree, 1.0), "potential": round(pot, 2), "target_tf": 0}
    if setup != "rsi_scalp" and runner_eligible(direction, price, htf, cfg, delta, gamma, premium, scale):
        out.update(mode="runner", target=price + direction * FAR * unit, stop=price - direction * cfg.runner_stop_atr * unit)
        return out
    target = price + direction * cfg.scalp_target_atr * unit
    if cfg.scalp_band_target:
        for tf in (5, 15):
            band = band_ahead(direction, htf, tf)
            if band is not None and (band - price) * direction >= cfg.scalp_min_target_atr * unit:
                target, out["target_tf"] = band, tf
                break
    out.update(mode="scalp", target=target, stop=price - direction * cfg.scalp_stop_atr * unit)
    return out


def take_profit_signs(pos: Position, snap: Snapshot, htf: Optional[HTFContext], price: float, cfg: Config) -> list:
    """Signs that the move has gone as far as it is likely to: the Bollinger
    band reached, RSI at 70 (calls) / 30 (puts), price turned away at a level."""
    d, out = pos.direction, []
    frames = {cfg.bar_minutes: snap, **(htf.snaps if htf is not None else {})}
    src = frames.get(cfg.rsi_scalp_tf)
    x = src.extras if src is not None else {}
    if "rsi" in x and "rsi_ob" in x and (x["rsi"] >= x["rsi_ob"] if d == 1 else x["rsi"] <= x["rsi_os"]):
        out.append(f"RSI {x['rsi']:.0f} on {tf_label(cfg.rsi_scalp_tf)}")
    for tf in (5, 15):
        band = band_ahead(d, htf, tf)
        if band is not None and (price - band) * d >= 0:
            out.append(f"{tf_label(tf)} Bollinger band reached")
            break
    for tf, s in frames.items():
        if tf <= 15 and s.components.get("support_resistance", 0.0) * d <= -0.4:
            out.append(f"turned away at a {tf_label(tf)} level")
            break
    return out


def _next_target(pos: Position, htf: Optional[HTFContext], price: float, cfg: Config):
    """The next Bollinger band beyond the current price, smallest timeframe first."""
    for tf in sorted(htf.snaps) if htf is not None else []:
        band = band_ahead(pos.direction, htf, tf)
        if band is not None and (band - price) * pos.direction >= cfg.scalp_min_target_atr * pos.unit:
            return band, tf
    return price + pos.direction * cfg.scalp_target_atr * pos.unit, 0


def _keep_open(pos: Position, price: float, cfg: Config) -> None:
    """Continuation: move the target on and pull the stop up behind price."""
    d = pos.direction
    pos.target_px, pos.target_tf = pos.cont_target, pos.cont_tf
    tight = price - d * cfg.continuation_stop_atr * pos.unit
    if (tight - pos.stop_px) * d > 0:
        pos.stop_px = tight
    pos.extensions += 1


def _may_continue(pos: Position, cfg: Config) -> bool:
    return cfg.continuation_hold and pos.cont_ok and pos.extensions < cfg.continuation_max_extensions


def _promote(pos: Position) -> None:
    pos.mode, pos.target_px, pos.can_extend = "runner", pos.entry_under + pos.direction * FAR * pos.unit, False


def manage_plan(pos: Position, snap: Snapshot, htf: Optional[HTFContext], price: float, cfg: Config) -> list:
    """Once per bar: refresh the band target, check whether a scalp may be
    kept open longer, and note any reason to sell."""
    d, notes = pos.direction, []
    if pos.mode == "scalp":
        if pos.target_tf:                                   # the band moves; the target moves with it
            band = band_ahead(d, htf, pos.target_tf)
            floor = pos.entry_under + d * cfg.scalp_min_target_atr * pos.unit
            if band is not None:
                pos.target_px = band if (band - floor) * d >= 0 else floor
        pos.can_extend = pos.setup != "rsi_scalp" and runner_eligible(d, price, htf, cfg, pos.delta, pos.gamma,
                                                                      pos.entry_price, pos.scale)
        tf = cfg.scalp_reversal_tf
        pos.exit_flag = (f"{tf_label(tf)} reversal: " + " + ".join(tf_clues(d, htf, tf))
                         if cfg.scalp_exit_on_reversal and tf_reversal(d, htf, tf, cfg) else "")
    else:
        tf = cfg.runner_reversal_tf
        if tf_reversal(d, htf, tf, cfg):
            pos.exit_flag = f"{tf_label(tf)} reversal: " + " + ".join(tf_clues(d, htf, tf))
        elif cfg.runner_exit_on_disagreement and trend_agreement(d, htf) < cfg.runner_min_agreement:
            pos.exit_flag = "larger timeframes no longer agree"
        else:
            pos.exit_flag = ""
    # The trade number: every signal on every timeframe, read in the trade's direction.
    signs = take_profit_signs(pos, snap, htf, price, cfg) if cfg.rsi_take_profit != "off" else []
    winning = (price - pos.entry_under) * d > 0
    if cfg.pressure_trading:
        raw, drivers = market_pressure(snap, htf, cfg)
        raw *= d
        drivers = [x[:-1] + ("+" if (x[-1] == "+") == (d == 1) else "-") for x in drivers]   # + = for this trade
        before = pressure_word(pos.pressure, cfg) if pos.pressure_set else ""
        pos.pressure = raw if not pos.pressure_set else cfg.pressure_smooth * raw + (1 - cfg.pressure_smooth) * pos.pressure
        pos.pressure_set, pos.pressure_peak = True, max(pos.pressure_peak, pos.pressure)
        word = pressure_word(pos.pressure, cfg)
        if word != before:
            notes.append(f"trade number {pos.pressure:+.0f}: {word.upper()} (biggest: {', '.join(drivers)})")
        pos.cont_ok = word == "continuation"
        pos.cont_target, pos.cont_tf = _next_target(pos, htf, price, cfg)
        if word == "reversal":
            pos.exit_flag = f"reversal: trade number {pos.pressure:+.0f} ({', '.join(drivers)})"
        elif pos.mode == "scalp":
            pos.exit_flag = ""                                   # the number replaces the 5-minute clue count for scalps
        if winning and word != "reversal" and pos.pressure_peak - pos.pressure >= cfg.pressure_fade:
            tight = price - d * cfg.rsi_take_profit_atr * pos.unit
            if (tight - pos.stop_px) * d > 0:
                pos.stop_px = tight
                notes.append(f"trade number fading ({pos.pressure_peak:+.0f} -> {pos.pressure:+.0f}): stop pulled up to {tight:.2f}")
    if signs and not pos.rsi_alerted:
        notes.append("take-profit sign: " + " + ".join(signs)
                     + (" (consider taking profit)" if winning else " (but the trade is not in profit)"))
    first = not pos.rsi_alerted
    pos.rsi_alerted = bool(signs)
    if signs and winning:
        if cfg.rsi_take_profit == "sell":
            pos.exit_flag = pos.exit_flag or "take profit: " + " + ".join(signs)
        elif cfg.rsi_take_profit == "tighten":
            tight = price - d * cfg.rsi_take_profit_atr * pos.unit
            if (tight - pos.stop_px) * d > 0:
                pos.stop_px = tight
                if first:
                    notes.append(f"stop pulled up to {tight:.2f} to protect the profit (it now follows price)")
    return notes


def plan_check(pos: Position, low: float, high: float, cfg: Config):
    """Stop or target reached on the underlying? A scalp that reaches its
    target while it qualifies for a longer trade is kept open instead."""
    d = pos.direction
    worst, best = (low, high) if d == 1 else (high, low)
    if (worst - pos.stop_px) * d <= 0:
        return "stop", pos.stop_px
    if (best - pos.target_px) * d >= 0:
        if pos.mode == "scalp" and pos.can_extend:
            _promote(pos)
            return None
        if pos.mode == "scalp" and _may_continue(pos, cfg):       # signs say the move is carrying on
            _keep_open(pos, pos.target_px, cfg)
            return None
        return ("target (Bollinger band)" if pos.target_tf else "target"), pos.target_px
    return None


def ladder_plan(pos: Position, cfg: Config) -> list:
    """Gain levels at which part of a longer trade is sold. A quarter at each
    of +25/+50/+75% needs 4+ contracts; with fewer, as many steps as leave
    one contract running (3 contracts: +50%, +75%; 2 contracts: +50%)."""
    steps = min(len(cfg.runner_ladder), max((pos.qty0 or pos.qty) - 1, 0))
    if steps == len(cfg.runner_ladder):
        return list(cfg.runner_ladder)
    return list(cfg.runner_ladder[1:1 + steps])


def ladder_due(pos: Position, option_price: float, cfg: Config):
    """(contracts to sell now, steps reached) for a longer trade's scale-out."""
    if pos.mode != "runner" or pos.qty <= 1:
        return 0, pos.ladder_done
    gain = option_price / pos.entry_price - 1
    reached = sum(1 for lv in ladder_plan(pos, cfg) if gain >= lv)
    if reached <= pos.ladder_done:
        return 0, pos.ladder_done
    step = max(1, (pos.qty0 or pos.qty) // 4)
    return min((reached - pos.ladder_done) * step, pos.qty - 1), reached


def exit_plan(pos: Position, snap: Snapshot, option_price: float, now: pd.Timestamp, cfg: Config) -> Optional[str]:
    """Reason to sell everything that is left, or None."""
    gain = option_price / pos.entry_price - 1
    if gain <= -cfg.stop_loss_pct:
        return "stop loss"
    if pos.unit:
        hit = plan_check(pos, snap.price, snap.price, cfg)
        if hit:
            return hit[0]
    if pos.mode == "runner" and pos.peak_price / pos.entry_price - 1 >= cfg.runner_ladder[-1] \
            and gain <= cfg.runner_lock_gain:
        return f"locked-in stop (+{cfg.runner_lock_gain:.0%})"
    if now >= now.normalize() + SESSION_CLOSE - pd.Timedelta(minutes=cfg.flatten_minutes_before_close) \
            or now.normalize() > pos.entry_time.normalize():
        return "end-of-day flatten"
    held = now - pos.entry_time
    if pos.mode == "scalp" and held >= pd.Timedelta(minutes=cfg.scalp_max_minutes * (1 + pos.extensions)):
        if pos.can_extend:
            _promote(pos)
        elif _may_continue(pos, cfg) and held < pd.Timedelta(minutes=cfg.runner_max_minutes):
            _keep_open(pos, snap.price, cfg)
        else:
            return "scalp time limit"
    if pos.mode == "runner" and held >= pd.Timedelta(minutes=cfg.runner_max_minutes):
        return "longer-trade time limit"
    if pos.mode == "scalp" and held < pd.Timedelta(minutes=cfg.scalp_min_minutes):
        return None                         # too early for reversal signs to close it
    return pos.exit_flag or None


def momentum_against(pos: Position, snap: Snapshot, cfg: Config) -> Optional[str]:
    """Is price moving against this position with momentum? Either a MACD
    cross with momentum against it, or price travelling fast the wrong way."""
    d = pos.direction
    if snap.components.get("macd", 0.0) * d <= -0.3:
        return "MACD crossed against it with momentum"
    if snap.extras.get("mom", 0.0) * d <= -cfg.conflict_momentum:
        return "price moving against it with momentum"
    return None


def conflict_exits(positions: dict, snaps: dict, cfg: Config) -> dict:
    """Related symbols held in opposite directions (a call on one, a put on
    another): any of them with momentum against it should be sold.
    Returns {symbol: reason}."""
    out = {}
    if not cfg.conflict_exit or len({p.direction for p in positions.values()}) < 2:
        return out
    for sym, p in positions.items():
        snap = snaps.get(sym.split("|")[0])
        why = momentum_against(p, snap, cfg) if snap is not None else None
        if why:
            others = [s for s, o in positions.items() if o.direction != p.direction]
            out[sym] = f"opposite trade open on {', '.join(others)}; {why}"
    return out


def reversal_warning(direction: int, snap: Snapshot, htf: Optional[HTFContext], cfg: Config) -> bool:
    """True when the weighted warnings against a position reach the threshold."""
    return clue_score(clues_against(direction, snap, htf), cfg) >= cfg.reversal_min_evidence


def _candle_ok(direction: int, snap: Snapshot, cfg: Config) -> bool:
    """Entry timing: the latest 1-minute candle must close the trade's way and
    must not be a reversal pattern against it."""
    if not cfg.candle_entry_confirm:
        return True
    return snap.extras.get("bar_dir", 0.0) * direction > 0 and snap.components.get("candles", 0.0) * direction > -0.3


def _entry_ok(direction: int, snap: Snapshot, htf: Optional[HTFContext], cfg: Config) -> bool:
    """Candle timing, and no reversal already showing on the scalp's exit timeframe."""
    if not _candle_ok(direction, snap, cfg):
        return False
    return not (cfg.skip_entry_into_reversal and tf_reversal(direction, htf, cfg.scalp_reversal_tf, cfg))


def entry_signal(snap: Snapshot, cfg: Config, htf: Optional[HTFContext] = None, now=None, model=None):
    """(right, setup) or None: the entry rules below, then the trade number
    must not already say the market is going the other way."""
    sig = _entry_signal(snap, cfg, htf, now, model)
    if sig and cfg.pressure_trading and cfg.exit_mode == "plan":
        num = market_pressure(snap, htf, cfg, now)[0] * (1 if sig[0] == "CALL" else -1)
        if num <= cfg.pressure_entry_min:
            return None
    return sig


def _entry_signal(snap: Snapshot, cfg: Config, htf: Optional[HTFContext] = None, now=None, model=None):
    """(right, setup) or None. right is "CALL" or "PUT"; setup says what
    triggered it: "model" (the direction model), "rsi_scalp" (RSI at an
    extreme on cfg.rsi_scalp_tf: a quick trade against the stretch) or "rules"."""
    plan = cfg.exit_mode == "plan"
    if cfg.entry_mode != "rules" and model is not None:
        right = model.signal(snap, htf, now, cfg.model_long_only)
        if right:
            d = 1 if right == "CALL" else -1
            if cfg.block_entry_on_reversal and reversal_warning(d, snap, htf, cfg):
                right = None
            elif plan and not _entry_ok(d, snap, htf, cfg):
                right = None
        if right:
            return right, "model"
    elif cfg.entry_mode == "rules":
        for direction, right in ((1, "CALL"), (-1, "PUT")):
            if snap.score * direction < cfg.entry_threshold:
                continue
            if snap.agreeing(direction) < cfg.min_agreeing_signals:
                continue
            if cfg.confirm_timeframes:
                if htf is None:
                    return None
                if htf.score * direction < cfg.htf_min_score:
                    continue
                if any(s * direction <= -cfg.htf_veto for s in htf.scores.values()):
                    continue
            if cfg.block_entry_on_reversal and reversal_warning(direction, snap, htf, cfg):
                continue  # don't buy into fresh reversal warnings
            if plan and not _entry_ok(direction, snap, htf, cfg):
                continue
            return right, "rules"
    if plan and cfg.rsi_scalps and htf is not None:
        src = snap if cfg.rsi_scalp_tf == cfg.bar_minutes else htf.snaps.get(cfg.rsi_scalp_tf)
        r = src.components.get("rsi", 0.0) if src is not None else 0.0
        x = src.extras if src is not None else {}
        extreme = abs(r) >= 0.6 and "rsi" in x and (                      # 70/30 is not enough for a scalp
            x["rsi"] >= x["rsi_ob"] + (cfg.rsi_scalp_overbought - cfg.rsi_overbought) if r < 0 else
            x["rsi"] <= x["rsi_os"] - (cfg.rsi_oversold - cfg.rsi_scalp_oversold))
        if extreme:
            d = 1 if r > 0 else -1
            if _candle_ok(d, snap, cfg) and not (cfg.model_long_only and d == -1):
                return ("CALL" if d == 1 else "PUT"), "rsi_scalp"
    return None


def exit_signal(pos: Position, snap: Snapshot, option_price: float, now: pd.Timestamp, cfg: Config,
                htf: Optional[HTFContext] = None) -> Optional[str]:
    """Reason to sell, or None to keep holding. `now` is exchange-local time."""
    if cfg.exit_mode == "plan":
        return exit_plan(pos, snap, option_price, now, cfg)
    pnl = option_price / pos.entry_price - 1
    peak_gain = pos.peak_price / pos.entry_price - 1

    if pnl <= -cfg.stop_loss_pct:
        return "stop loss"
    if cfg.exit_mode == "dynamic" and pos.unit:
        hit = dynamic_check(pos, snap.price, snap.price, cfg)
        if hit:
            return hit[0]
    elif pnl >= cfg.take_profit_pct:
        return "take profit"
    if cfg.trailing_stop and peak_gain >= cfg.trail_activate_pct and option_price <= pos.peak_price * (1 - cfg.trail_pct):
        return "trailing stop"

    if now >= now.normalize() + SESSION_CLOSE - pd.Timedelta(minutes=cfg.flatten_minutes_before_close) \
            or now.normalize() > pos.entry_time.normalize():
        return "end-of-day flatten"
    if cfg.enforce_hold_limit and past_suggested_hold(pos, now, cfg):
        return "time stop"

    if now - pos.entry_time < pd.Timedelta(minutes=cfg.min_hold_minutes):
        return None  # let the trade breathe; hard stops above still apply
    if cfg.model_reversal_exit and pos.rev_count >= cfg.reversal_confirm_bars:
        return "reversal (model turned against the trade)"
    if cfg.reversal_exit and reversal_warning(pos.direction, snap, htf, cfg):
        return "reversal: " + " + ".join(clues_against(pos.direction, snap, htf))
    if cfg.signal_flip_exit:
        if snap.score * pos.direction <= -cfg.flip_threshold:
            return f"signal flipped ({snap.score:+.2f})"
        if htf is not None and htf.score * pos.direction <= -cfg.htf_flip:
            return f"higher timeframe turned ({htf.score:+.2f})"
    return None


def past_suggested_hold(pos: Position, now: pd.Timestamp, cfg: Config) -> bool:
    return now - pos.entry_time >= pd.Timedelta(minutes=cfg.suggested_hold_minutes)


def position_size(equity: float, premium: float, cfg: Config, planned_loss: float = None,
                  budget: float = 1.0) -> int:
    """Contracts sized so a stop-out costs about risk_per_trade_pct of equity.
    planned_loss = expected loss per share at this trade's own stop (dynamic
    exits); without it the premium backstop (stop_loss_pct) is assumed."""
    if premium <= 0:
        return 0
    if cfg.fixed_contracts:
        return max(1, round(cfg.fixed_contracts * budget))
    loss = premium * cfg.stop_loss_pct
    if planned_loss:
        loss = min(loss, max(planned_loss, 0.10 * premium))
    by_risk = equity * cfg.risk_per_trade_pct * budget / (loss * 100)
    by_cap = equity * cfg.max_position_pct / (premium * 100)
    return max(0, math.floor(min(by_risk, by_cap)))


def in_entry_window(now: pd.Timestamp, cfg: Config) -> bool:
    if cfg.entry_cutoff and now > now.normalize() + pd.Timedelta(cfg.entry_cutoff + ":00"):
        return False
    o = now.normalize() + pd.Timedelta(hours=9, minutes=30)
    c = now.normalize() + SESSION_CLOSE
    return o + pd.Timedelta(minutes=cfg.skip_open_minutes) <= now <= c - pd.Timedelta(minutes=cfg.skip_close_minutes)
