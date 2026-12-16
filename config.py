"""All tunable settings live here."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Config:
    # ---- universe / data -------------------------------------------------
    symbols: List[str] = field(default_factory=lambda: ["SPY", "QQQ", "SPX"])
    bar_minutes: int = 1            # bar size entries/exits run on
    # higher timeframes (minutes) that must confirm the trade direction
    # 390 = one full session = the daily candle
    confirm_timeframes: List[int] = field(default_factory=lambda: [5, 15, 390])
    htf_weights: Dict[int, float] = field(default_factory=lambda: {5: 0.3, 15: 0.4, 390: 0.3})
    htf_min_score: float = 0.10     # blended higher-TF score must lean our way
    htf_veto: float = 0.25          # any single higher TF this far against = no trade
    htf_flip: float = 0.25          # sell if blended higher-TF score turns this far against
    htf_min_bars: int = 60          # bars a higher TF needs before it is trusted
    daily_min_bars: int = 40        # ...and for the daily candles
    # SPX has no free index feed on Alpaca: read signals from SPY, scale price
    # partner symbol for relative-strength inputs (quant.py)
    pairs: Dict[str, str] = field(default_factory=lambda: {"SPY": "QQQ", "QQQ": "SPY"})
    signal_proxy: Dict[str, str] = field(default_factory=lambda: {"SPX": "SPY", "XSP": "SPY"})
    proxy_ratio: Dict[str, float] = field(default_factory=lambda: {"SPX": 10.0, "XSP": 1.0})
    strike_steps: Dict[str, float] = field(default_factory=lambda: {"SPX": 5.0})
    lookback_bars: int = 150        # window used for patterns and S/R
    data_feed: str = "iex"          # "iex" (free Alpaca) or "sip" (paid)

    # ---- indicators ------------------------------------------------------
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    rsi_period: int = 14
    rsi_overbought: float = 70.0    # RSI at or above this = bearish reversal signal (at normal momentum)
    rsi_oversold: float = 30.0      # RSI at or below this = bullish reversal signal (at normal momentum)
    # The two lines move with momentum: in a strong move RSI can stay extreme, so
    # it must go further (up to 70+8 = 78 / 30-8 = 22) before it counts as a
    # reversal sign; in a quiet market the lines come in a little (to about 68 / 32).
    rsi_momentum_shift: float = 8.0     # most the lines move; 0 = fixed lines
    rsi_momentum_bars: int = 10         # momentum = price change over this many bars, in ATRs
    rsi_normal_momentum: float = 0.45   # typical momentum: the lines sit at their base values
    rsi_strong_momentum: float = 2.0    # momentum at which they are fully moved out
    macd_full_momentum: float = 2.0 # a cross that swings the histogram this many times its usual size counts fully
    macd_min_strength: float = 0.25 # crosses weaker than this fraction of full are ignored
    atr_period: int = 14
    trend_ema: int = 50
    ma_period: int = 20             # moving average for the crossover signal (20 bars; on the daily chart, 20 days)
    ma_cross_bars: int = 3          # a cross counts for this many bars
    pivot_left: int = 3             # bars each side that define a swing point
    pivot_right: int = 3

    # ---- signal weights (normalised automatically) -----------------------
    weights: Dict[str, float] = field(default_factory=lambda: {
        "macd": 0.15,
        "bollinger": 0.10,
        "vwap": 0.15,
        "support_resistance": 0.15,
        "candles": 0.15,
        "chart_patterns": 0.15,
        "rsi": 0.05,
        "trend": 0.10,
        "volume": 0.05,
    })

    # ---- how entries are decided -------------------------------------------
    # "signals" = one learned model per signal, cross-referenced over 1m/5m/15m, votes combined (direction.py)
    # "model"   = one combined model over all signals
    # "rules"   = the original fixed score thresholds below
    entry_mode: str = "model"
    model_quantile: float = 0.10    # trade the model's most extreme 10% of readings each way.
                                    # Lower = fewer trades on stronger readings.
                                    # Higher = more trades, weaker signals. Allowed: 0.01 0.02 0.05 0.10 0.20
    signal_models_file: str = "signal_models.joblib"
    model_long_only: bool = False   # True = calls only (tested better, but in mostly rising years)
    direction_file: str = "direction.joblib"

    # ---- entry -----------------------------------------------------------
    entry_threshold: float = 0.35   # |composite| needed to open (range -1..1)
    min_agreeing_signals: int = 5   # signals that must point the same way
    cooldown_minutes: int = 5       # wait after an exit before re-entering
    skip_open_minutes: int = 5      # no new entries right after the open
    skip_close_minutes: int = 30    # last entry 15:30, leaves room to work
    entry_cutoff: str = ""          # e.g. "12:00" = no new entries after noon; "" = all day

    # ---- exits -----------------------------------------------------------
    # Tuned on 2011/2014/2016 and checked on 2018-2020 + 2023:
    # a small target with a wide stop and no early signal-based selling gave
    # the highest win rate that still made money in the simulations.
    # "plan"    = short scalps, with a longer scale-out trade when the bigger picture agrees (settings below)
    # "dynamic" = ATR target/stop/trailing per trade (the dyn_* settings); "fixed" = the two % below
    exit_mode: str = "plan"

    # ---- trade plan (exit_mode = "plan") ------------------------------------
    # Budget: how much of the normal risk to use, by how many of the larger
    # timeframes (5m, 15m, daily) have a trend that agrees with the trade.
    budget_by_agreement: Dict[int, float] = field(default_factory=lambda: {0: 0.5, 1: 0.75, 2: 1.0, 3: 1.5})
    candle_entry_confirm: bool = True   # enter only when the latest 1-minute candle supports the trade
    skip_entry_into_reversal: bool = True   # no new trade while the 5-minute chart already shows a reversal against it
    rsi_scalps: bool = True             # also take quick reversal scalps when RSI hits an extreme
    rsi_scalp_overbought: float = 78.0  # scalps need a real extreme: RSI at or above this (puts)...
    rsi_scalp_oversold: float = 22.0    # ...or at or below this (calls). Both move with momentum like the 70/30 lines
    rsi_take_profit: str = "tighten"    # in a trade, when RSI reaches 70 (calls) / 30 (puts): "alert" = only tell me,
                                        # "tighten" = also pull the stop up close behind price if in profit, "sell" = sell if in profit
    rsi_take_profit_atr: float = 0.5    # "tighten": how close behind price the stop goes (in ATRs)
    rsi_scalp_tf: int = 5               # ...on this timeframe (1 or 5 minutes)
    # Short-term trade (every trade starts as one)
    scalp_stop_atr: float = 1.5         # stop, in 15-minute ATRs from entry
    scalp_band_target: bool = True      # target = the Bollinger band ahead (5m, else 15m), sold when touched
    scalp_min_target_atr: float = 0.5   # a band closer than this is not used as the target
    scalp_target_atr: float = 1.0       # target when no band is usable
    scalp_min_minutes: int = 5          # reversal signs can't close a scalp before this (stops still can)
    scalp_max_minutes: int = 30         # scalps are closed after this long...
    scalp_exit_on_reversal: bool = True # ...or when the next timeframe up shows a reversal
    scalp_reversal_tf: int = 5
    tf_reversal_min: float = 2.0        # reversal signs needed on that timeframe (each counts 1.0 by default)
    # Longer trade: only when the potential gain is large and the larger timeframes agree
    runner_min_potential: float = 1.5   # option could gain 150%+ if price reaches the daily/15m band ahead
    runner_min_agreement: int = 2       # at least this many of 5m/15m/daily trends agree
    runner_stop_atr: float = 2.0
    runner_ladder: List[float] = field(default_factory=lambda: [0.25, 0.50, 0.75])   # sell a quarter at each gain
    runner_lock_gain: float = 0.50      # after the last step, the rest is sold if the gain falls back to +50%
    runner_max_minutes: int = 300       # longer trades are closed after 5 hours at most
    runner_reversal_tf: int = 15        # the rest is also sold on a reversal on this larger timeframe
    runner_exit_on_disagreement: bool = True   # ...or when fewer than runner_min_agreement timeframes still agree

    take_profit_pct: float = 0.25   # fixed mode: sell if premium rises 25%
    stop_loss_pct: float = 0.75     # all modes: hard floor, sell if premium falls 75%

    # Selective alternative (fewer trades, tested closer to break-even):
    #   model_quantile 0.02, dyn_target_atr 1.5, dyn_stop_atr 2.5, dyn_trail_atr 0.0
    # dynamic exits: each trade gets its own target and stop on the underlying's
    # price, measured in units of the 15-minute ATR ("A") at entry.
    dyn_target_atr: float = 0.0     # target distance; 0 = no target, ride until the stop or a reversal
    dyn_trail_atr: float = 2.0      # trailing stop this far behind the best price reached (0 = off)
    dyn_stop_atr: float = 2.0       # initial stop distance
    dyn_use_levels: bool = False    # True = aim at the next resistance/support (tested slightly worse)
    dyn_level_buffer_atr: float = 0.15
    dyn_tighten_on_reversal: bool = True   # reversal warning -> pull the stop in
    dyn_lock_atr: float = 1.5       # ...to this far behind price if the trade is in profit
    dyn_tight_atr: float = 2.5      # ...or this far if it is not
    dyn_extend_on_strength: bool = True    # at target with no warning and trend still agreeing -> let it run
    dyn_extend_atr: float = 1.0     # move target this much further and lock the gain behind it
    dyn_max_extensions: int = 2
    model_reversal_exit: bool = False   # sell when the entry model itself turns against the trade
    model_reversal_quantile: float = 0.10   # ...at least this strongly (its opposite 10%); 0.50 = any lean against
    reversal_confirm_bars: int = 3      # ...for this many 1-minute bars in a row
    reversal_needs_warning: bool = False    # ...and only if the chart reversal warning agrees
    reversal_exit: bool = False     # sell on chart reversal warnings alone (tested: lowered win rate and returns)
    block_entry_on_reversal: bool = False  # skip entries when warnings show against them
    reversal_min_evidence: float = 3.0  # weighted warnings that count as a reversal (alerts always on)
    signal_flip_exit: bool = False  # sell when the score / higher timeframes turn against the trade
    flip_threshold: float = 0.20
    htf_flip: float = 0.25
    trailing_stop: bool = False     # tested: cut winners short
    trail_activate_pct: float = 0.15
    trail_pct: float = 0.15
    min_hold_minutes: int = 10      # signal-based exits wait this long (stops don't)
    suggested_hold_minutes: int = 120  # alert when a trade runs longer than this
    enforce_hold_limit: bool = False   # True = also sell at that point (tested: hurt results)
    flatten_minutes_before_close: int = 5   # everything closed by 15:55, no swings

    # ---- adaptive weights (adaptive.py) ------------------------------------
    adapt_enabled: bool = True       # re-learn weights from the trade journal
    adapt_every_days: int = 14       # how often
    adapt_min_trades: int = 50       # don't learn from fewer trades than this
    adapt_lookback_days: int = 90    # only look at trades this recent
    adapt_half_life_days: int = 30   # a 30-day-old trade counts half as much
    adapt_rate: float = 0.5          # move half-way to the new weights each update
    clue_followup_minutes: int = 15  # judge an exit warning by the next 15 min
    learned: Optional[dict] = None   # filled from learned_weights.json

    # ---- opposite trades on related symbols ----------------------------------
    # SPY, QQQ and SPX mostly move together. Holding a call on one and a put on
    # another is allowed, but if momentum turns against one of them it is sold.
    conflict_exit: bool = True
    conflict_momentum: float = 0.75     # price speed against the trade (in typical-move units) that counts as momentum

    # ---- market context (context.py; untested on history) --------------------
    event_filter: bool = True           # no new trades around Fed / CPI / jobs releases (events.csv)
    event_block_before: int = 10        # minutes before a release during market hours
    event_block_after: int = 20         # minutes after it
    event_open_skip_minutes: int = 20   # after an 08:30 release, skip this much of the open
    context_filter: bool = True         # leading stocks or the volatility gauge can veto a trade
    context_block_level: float = 1.0    # how hard they must be moving the other way (typical 15-min moves)
    leader_symbols: List[str] = field(default_factory=lambda: ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META"])
    vix_proxy: str = "VIXY"             # ETF tracking VIX futures (Alpaca has no VIX index data)

    track_skipped: bool = True          # follow trades the filters blocked to see how they would have done (journal/skipped.jsonl)
    daily_report: bool = True           # write journal/reports/<date>.txt after the close

    # ---- the trade number: one figure from EVERY signal on EVERY timeframe ------
    # -100 .. +100 for the market (bullish positive). For an open trade it is read in
    # the trade's direction: positive = the move is continuing, negative = it is reversing.
    pressure_trading: bool = True
    number_model_file: str = "number_model.json"   # weights fitted on price history by fit_number.py; if the file is
                                                   # missing, the hand-set pressure_weights below are used instead
    number_tree_file: str = "number_tree.joblib"   # stronger version (boosted trees, fit_number.py); used when present.
                                                   # The json weights then only explain which readings are pushing hardest.
    pressure_weights: Dict[str, float] = field(default_factory=lambda: {
        "macd": 1.0, "bollinger": 1.0, "rsi": 1.0, "support_resistance": 1.0, "ma_cross": 0.75, "vwap": 0.75,
        "candles": 0.75, "chart_patterns": 0.75, "volume": 0.75, "trend": 0.75, "clues": 1.0})
    pressure_tf_weights: Dict[int, float] = field(default_factory=lambda: {1: 0.2, 5: 0.3, 15: 0.3, 390: 0.2})
    pressure_gain: float = 3.0          # scales the raw average up to the -100..+100 range
    pressure_smooth: float = 0.5        # 1 = use each bar's number as is; lower = smoother
    continuation_level: float = 25.0    # trade number at or above this = continuation: keep the trade open
    reversal_level: float = -25.0       # at or below this = reversal: sell
    pressure_fade: float = 40.0         # fallen this far from its best while in profit = tighten the stop
    pressure_entry_min: float = 40.0    # only open a trade when its number is at least this (25 = more trades, slightly worse in tests)
    continuation_hold: bool = True      # at its target or time limit, a trade in continuation stays open
    continuation_stop_atr: float = 1.0  # each time it is kept open, the stop is pulled to this far behind price
    continuation_max_extensions: int = 6

    # ---- both sides during a reversal ------------------------------------------
    hedge_on_reversal: bool = True      # while a trade's number is at or below hedge_level, the opposite side may be
    hedge_level: float = 0.0            # bought on the same symbol if an entry signal fires for it
    decide_level: float = 25.0          # market number beyond +/- this = direction decided: the wrong side is sold at once

    # ---- safety --------------------------------------------------------------
    close_unknown_positions: bool = True    # sell any SPY/QQQ/SPX option at the broker that the bot is not tracking
                                            # (left from an earlier day or a lost state.json). Set False if you also
                                            # trade these options by hand in the same account.
    one_side_per_symbol: bool = True        # never buy while the account already holds any option on that symbol
    broker_stop: bool = True                # also leave a stop order at Alpaca for every trade: a safety net that still
                                            # works if the bot, your computer or the connection stops. Day orders only, so
                                            # it lapses at 16:00; the bot sells anything left over when it next runs.
    broker_stop_cushion: float = 1.5        # the safety stop sits this many times further below the entry than the bot's
                                            # own stop (never below the -75% backstop), so the bot normally sells first
    close_on_stop: bool = True              # sell every open trade when the bot is stopped (Stop button, Ctrl+C or an
                                            # unexpected exit) while the market is open

    # ---- live order flow and futures (flow.py; no history to test on) -----------
    flow_source: str = "auto"           # "auto" = Schwab real-time data when it is set up (schwab_feed.py), otherwise Alpaca;
                                        # "alpaca" = never use Schwab
    order_flow: bool = True             # read recent trades and the quote for each symbol (from Alpaca)
    flow_min_trades: int = 20           # fewer trades than this in a window = no reading
    flow_filter: bool = True            # may block a trade that goes hard against the flow / futures
    flow_block_level: float = 0.35      # 5-minute flow this far against the trade blocks it (-1..+1 scale)
    flow_veto_min_trades: int = 100     # ...but only when there were at least this many trades to judge by
    futures_source: str = "yahoo"       # "yahoo" (free, ~10 min delayed, needs: pip install yfinance) or "none"
    futures_max_age_min: float = 2.0    # futures may block a trade only if their last price is this fresh (never with "yahoo")

    # ---- orders ----------------------------------------------------------------
    mid_price_orders: bool = True       # start at the middle of the bid/ask and step toward the other side
    order_steps: int = 3                # price steps from mid to the far side
    order_step_seconds: int = 5         # wait at each step

    # ---- quant layer ---------------------------------------------------------
    # 1) Edge vs cost: take a trade only if the model's expected move would earn
    #    more on the option than the trade costs (spread + time decay + fees).
    edge_filter: bool = True
    min_edge_ratio: float = 1.0         # expected gain / cost needed. Below 1.0 the bot's own forecast says the trade
                                        # loses money after costs. Was 0.15 (about 3 trades per symbol per day);
                                        # 1.0 means far fewer trades, possibly none on many days. 0 = off (every signal)
    forecast_shrink: float = 0.2        # the model overstates the size of moves about 5x on unseen data; scale it down
    # 2) Option pricing: compare what the option costs with what recent actual
    #    volatility says it should cost. (Live only; cannot be backtested here.)
    iv_check: bool = True
    iv_fair_ratio: float = 1.15         # options normally price in a bit more than recent volatility
    max_iv_to_realized: float = 2.0     # skip contracts priced above this multiple of recent volatility
    iv_richness_weight: float = 1.0     # how hard paying above fair value counts against a contract
    # 3) Sizing: "confidence" = by how strong the model's reading is and by the
    #    volatility regime; "agreement" = by how many larger timeframes agree.
    sizing_mode: str = "confidence"
    budget_by_confidence: Dict[float, float] = field(default_factory=lambda: {0.10: 0.75, 0.05: 1.0, 0.02: 1.25, 0.01: 1.5})
    rsi_scalp_budget: float = 0.5       # RSI scalps are not model signals: half size
    high_vol_level: float = 1.5         # volatility this many times its 10-day norm...
    high_vol_budget: float = 0.75       # ...cuts the budget to this fraction
    max_daily_risk_pct: float = 0.05    # stop opening trades once today's planned risk adds up to 5% of the account

    # ---- contract selection ----------------------------------------------
    # the greeks decide which contract to buy (contracts.py)
    min_dte: int = 1                # trading days to expiry; 0 also allows same-day (0DTE)
    max_dte: int = 5
    min_delta: float = 0.35         # only contracts with delta in this band
    max_delta: float = 0.65
    target_delta: float = 0.50      # mild preference for at-the-money
    greeks_delta_pull: float = 0.5  # strength of that preference (0 = none)
    greeks_expected_hold_minutes: int = 30  # hold time used to cost theta and size the move
    max_theta_burn_pct: float = 0.06  # skip if theta eats > 6% of premium over that hold
    greeks_iv_weight: float = 1.0   # how hard to penalise IV above neighbouring strikes
    strikes_each_side: int = 6      # strikes considered above/below the money (backtest)
    max_spread_pct: float = 0.10    # skip contracts with spread > 10% of mid
    min_open_interest: int = 100

    # ---- risk ------------------------------------------------------------
    risk_per_trade_pct: float = 0.01    # lose at most ~1% of equity at the stop
    max_position_pct: float = 0.10      # premium per trade <= 10% of equity
    max_open_positions: int = 4
    daily_loss_limit_pct: float = 0.03  # stop opening trades after -3% on the day

    fixed_contracts: int = 0            # >0 = always trade this many (used by simulate.py)

    # ---- backtest assumptions --------------------------------------------
    start_equity: float = 25_000.0
    commission_per_contract: float = 0.05   # Alpaca: $0 commission on stock/ETF options, about $0.05 regulatory
                                            # fees per contract per side. SPX/XSP index options cost about $0.55+.
    slippage_pct: float = 0.01      # paid on every fill, as a share of premium
    iv_multiplier: float = 1.15     # implied vol assumed = realised vol x this
    risk_free_rate: float = 0.04
    strike_step: float = 1.0


SETTINGS_FILE = "settings.json"     # changes made in the app (app.py); anything not in it keeps the default above


def load_config(path: str = SETTINGS_FILE) -> "Config":
    """Config with the app's saved settings applied. Backtests use plain Config()."""
    import json
    import os
    cfg = Config()
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        for k, v in saved.items():
            if hasattr(cfg, k):
                cur = getattr(cfg, k)
                if isinstance(cur, dict) and isinstance(v, dict) and cur and isinstance(next(iter(cur)), int):
                    v = {int(a): b for a, b in v.items()}       # JSON turns number keys into text
                setattr(cfg, k, v)
    return cfg
