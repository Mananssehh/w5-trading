# Options signal bot

Buys calls when the weight of evidence is bullish, puts when bearish, and
sells when it detects a reversal or hits a risk limit. Long options only, so
the most a trade can lose is the premium paid.

## Files

| File | What it does |
|---|---|
| `config.py` | Every setting: weights, thresholds, stops, contract selection, risk |
| `mtf.py` | Builds 5m/15m bars from the 1m data and blends their signals |
| `contracts.py` | Chooses which option to buy from delta, gamma, theta, vega and IV |
| `control.py` | Pause, resume, or close trades by hand while the bot runs |
| `journal.py` | Records every alert and trade with the signal values at entry |
| `adaptive.py` | Re-learns the weight of every entry signal and exit warning every 2 weeks |
| `get_data.py` | Downloads free 1-minute S&P 500 / Nasdaq 100 history |
| `simulate.py` | Runs the backtester over all of it and builds the training journal |
| `optimize.py` | Searches entry/exit settings on tuning years and checks them on held-out years |
| `direction.py` | The entry models: one per signal (`signal_models.joblib`) and one combined (`direction.joblib`) |
| `quant.py` | Statistical model inputs: stretch, recent moves, gap, opening range, volatility regime, SPY vs QQQ |
| `analyze.py` | Full breakdown of any trade journal, simulated or your own |
| `walkforward.py` | Tests settings with a model that never saw the test years |
| `research_edge.py` | Tests directly whether the signals predict the next move |
| `train_model.py` | Learns win rate and expected return per variable from the journal |
| `signals.py` | Indicators, the 8 signals, reversal detection, composite score |
| `strategy.py` | Entry, exit and position-sizing rules (shared by backtest and live) |
| `backtest.py` | Backtester with modelled option prices |
| `bot.py` | Live loop on Alpaca (paper by default) |

## How it trades

Day trades only on SPY, QQQ and SPX (XSP also supported). Everything is sold by 15:55 ET.

- **Timeframes:** signals are computed on 1-minute, 5-minute, 15-minute and
  daily candles. Trades are entered on the 1-minute chart.
- **Entry (`entry_mode = "model"`):** one model reads every signal on all four
  timeframes plus statistical inputs (`quant.py`), predicts the next 60 minutes,
  and trades its most confident 10% of readings each way
  (`model_quantile`): call if bullish, put if bearish.
  - The latest 1-minute candle must close the trade's way and must not be a
    reversal pattern against it (`candle_entry_confirm`).
  - No entry while the 5-minute chart already shows a reversal against it.
  - **RSI scalps:** when the 5-minute RSI crosses its overbought or oversold
    line, the bot takes a quick trade the other way. The lines are 70 / 30 at
    typical momentum and move with it: out to 78 / 22 in a strong move, in to
    about 68 / 32 in a quiet market (`rsi_overbought`, `rsi_oversold`, `rsi_momentum_shift`).
- **Edge vs cost filter:** after the contract is chosen, the model's forecast
  is turned into an expected gain on that option and compared with the cost
  of the trade (spread, time decay, fees). The trade is taken only if the gain
  is at least 1.0x the cost (`min_edge_ratio = 1.0`, changed from 0.15 on
  8 Dec 2026): below 1.0 the bot's own forecast says the trade loses money after
  costs. Expect far fewer trades, possibly none on many days. 0 turns it off.
- **Option-pricing check:** each contract's price is compared with what recent
  actual volatility says it should cost. Overpriced contracts rank lower;
  above 2x they are skipped (`iv_check`). Not backtested.
- **Budget:** normal risk is about 1% of the account at the trade's stop,
  scaled 0.75x to 1.5x by how extreme the model's reading is, 0.5x for RSI
  scalps, and cut by a quarter when volatility is 1.5x its norm
  (`sizing_mode = "confidence"`; `"agreement"` sizes by larger-timeframe
  agreement instead). No new trades once the day's planned risk reaches 5% of the account.
- **Every trade starts as a short scalp:**
  1. Target: the Bollinger band ahead (5-minute, else 15-minute); sold when touched
  2. Stop: 1.5x the 15-minute ATR
  3. Sold when the 5-minute chart shows 2+ reversal signs against it
  4. Sold after 30 minutes; reversal signs can't close it in the first 5
- **It is kept open longer only if** at least 2 of the larger timeframes agree,
  the 15-minute chart shows no reversal, and the option could gain 150%+ if
  price reaches the daily (or 15-minute) band ahead. Checked at entry and
  again when a scalp reaches its target or time limit. Then:
  1. A quarter is sold at +25%, +50% and +75%
     (3 contracts: +50% and +75%; 2 contracts: +50%; 1 contract: none)
  2. Once +75% has been reached, the rest is sold if the gain falls back to +50%
  3. The rest is also sold on 15-minute reversal signs, or when fewer than
     2 larger timeframes still agree
- **Longer trades** are closed after 5 hours at most (`runner_max_minutes`).
- **Opposite trades on related symbols:** SPY, QQQ and SPX mostly move together.
  A call on one and a put on another may be held at the same time, but if
  price moves against one of them with momentum (a MACD cross with momentum,
  or a fast move the wrong way) that one is sold (`conflict_exit`).
- **Backstops:** -75% of premium on any trade; all positions sold at 15:55 ET.
- **Contracts:** chosen by the greeks, see below.
- **Entries** from 09:35 to 15:30; 5-minute cooldown after each exit; one open trade per symbol.

All of these are settings in the "trade plan" block of `config.py`. Earlier
exit styles are still available with `exit_mode = "dynamic"` or `"fixed"`.

## Which option it buys (greeks)

For each signal the bot looks at every strike near the money on every expiry
from `min_dte` to `max_dte` trading days out (default 1 to 5) and scores each
contract for a typical move over a 30-minute hold:

| Greek | How it is used |
|---|---|
| Delta | Must be 0.35 to 0.65; sets how much the option gains per $1 move; mild pull toward 0.50 |
| Gamma | Adds to the gain if right and cushions the loss if wrong |
| Theta | Decay over the hold is a cost; contracts losing more than 6% of premium to it are skipped |
| Vega / IV | Paying a higher implied volatility than neighbouring strikes counts as a cost |

Score = (reward if right - costs) / (loss if wrong + costs), where costs are
theta decay, the bid/ask spread and any IV overpayment. Highest score wins.
The chosen contract's greeks are printed with each buy and saved in the
journal, so `train_model.py` can show whether they affect results.

Same-day (0DTE) contracts are excluded unless you set `min_dte = 0`. All
settings are in the contract-selection block of `config.py`. If the data feed
doesn't supply greeks, they are calculated from the option's price.

## Manual controls

In a second terminal, from the bot's folder:

```bash
python control.py pause        # no new trades; alerts keep coming
python control.py resume
python control.py close SPY    # sell the open SPY trade now
python control.py close-all
python control.py status
```

The bot reacts within about 15 seconds. While paused it still logs every buy
alert (marked `paused`) and still manages and sells positions it already
holds; use `close-all` if you want those out too.

## Learning from trades

Every alert goes to `journal/alerts.jsonl` (including ones not traded, with
the reason). Every closed trade goes to `journal/trades.jsonl` with:

- each signal's value on 1m, 5m and 15m at entry (positive = it supported the trade)
- every named pattern showing, time of day, weekday, volume, volatility, RSI, distance from VWAP
- the outcome: P&L, % return, win/loss, minutes held, best and worst point, exit reason

```bash
python train_model.py                                # live journal
python train_model.py journal_backtest/trades.jsonl.gz  # simulated journal
```

It prints win rate and average return for each variable and each pattern,
then (with 200+ trades) trains a model for win probability and expected
return, tested on the newest 30% of trades. Backtests write the same journal
to `journal_backtest/` (`--append` to combine several runs), which is the
fastest way to get enough trades; those use modelled option prices, so trust
live/paper journals more. Manual closes are included and tagged in `reason`.

## Adaptive weights

In `"signals"` mode the 2-week update re-learns the **vote weight of each
signal** from your own trades (which signals' votes agreed with winners, and
by how much), starting from equal weights. The exit-warning weights drive
stop tightening in every mode. The per-timeframe entry weights below apply
fully only with `entry_mode = "rules"`.

Every 14 days the bot re-learns how much to trust each variable, from its own
journal. It checks at start-up and once a day while the market is closed.

- **Entry weights:** each of the 8 signals, separately on 1m, 5m and 15m
- **Timeframe weights:** how much 5m vs 15m confirmation counts
- **Exit weights:** each kind of reversal warning (candle, MACD cross, MACD
  fade, RSI divergence, RSI leaving an extreme, key level, Bollinger, VWAP,
  chart pattern). A reversal warning fires when the weighted warnings add up
  to 3.0 (alert only unless `reversal_exit = True`).

Each variable is scored on both **success rate** (did trades win when it
supported them) and **how successful** (size of the % gains and losses).
Exit warnings are scored by what price did in the 15 minutes after each one
appeared during a trade (`journal/clues.jsonl`).

Safeguards: needs 50+ trades from the last 90 days, recent trades count more,
weights move only half-way per update, and none can go below 0.4x or above
2.5x its default.

```bash
python adaptive.py --show     # current weights and each variable's record
python adaptive.py --force    # update now
python adaptive.py --reset    # back to the defaults
python backtest.py --csv SPY_1min.csv --symbol SPY --adaptive   # test with 2-week re-learning
```

Settings are the `adapt_*` lines in `config.py` (`adapt_enabled = False` turns
it off). Learned weights live in `learned_weights.json`; every update is also
appended to `weights_history.jsonl`.

### SPX
Alpaca trades SPX/SPXW options but gives no SPX index price, so SPX signals
are read from SPY bars and the price is estimated as SPY x 10. An at-the-money
SPX contract costs roughly $1,500-3,000, so on a $25k account the 1% risk rule
sizes it to 0 contracts and the bot skips it. Use XSP (1/10 of SPX), or raise
`risk_per_trade_pct` deliberately.

## Included models

`direction.joblib`, `signal_models.joblib`, `number_tree.joblib` and `number_model.json`
are the trained models the bot needs to run. They were trained on 2010-2023, so do not
use them to backtest those years. After paper trading, `python analyze.py` gives a full
breakdown of your own trades.

## Signals

Each scores from -1 (bearish) to +1 (bullish) on every timeframe.

- **MACD**: only at crossovers (a reversal sign), weighted by the momentum of the cross; weak crosses score nothing
- **Bollinger bands**: reversal sign when price reaches a band, stronger once it turns back; the bands are also the scalp's price target
- **VWAP**: distance above/below session VWAP, reclaim/loss
- **Support & resistance**: levels clustered from swing points; breakouts, breakdowns, bounces, rejections
- **Candlesticks**: engulfing, hammer, shooting star, morning/evening star, doji, three soldiers/crows. Used as a model input, for entry timing, and as a reversal sign on exits
- **Chart patterns**: double top/bottom, head & shoulders and inverse, squeeze breakouts, higher-high/lower-low structure
- **RSI**: only at extremes: a reversal sign, and the trigger for quick reversal scalps. The lines (70 / 30) move out in strong momentum and in when the market is quiet
- **Trend**: price against its 50-bar average and short against long average; this is what "timeframes agree" counts
- **Volume**: volume against normal for the time of day, building or fading, in the direction of the current move

**Reversal signs** on a timeframe: opposing candle pattern, MACD cross with
momentum, RSI extreme, RSI divergence, rejection at a key level, Bollinger
band reached, VWAP lost, opposing chart pattern, volume turning. Two or more
together count as a reversal (`tf_reversal_min`).

## Run it

```bash
pip install -r requirements.txt

python backtest.py --synthetic           # check everything runs
python backtest.py --csv SPY_1min.csv --symbol SPY   # your 1-minute bars: timestamp,open,high,low,close,volume

export APCA_API_KEY_ID=...               # Alpaca paper keys
export APCA_API_SECRET_KEY=...
python bot.py --dry-run                  # log signals only
python bot.py                            # paper trading
```

Real money needs both `--live` and `ALLOW_LIVE_TRADING=yes`.

## Limits to know about

- **No reliable edge found.** The signals barely predict direction; the best
  simulated result is about break-even.
- **Most trades lose.** The current exits win about 39% of the time and rely
  on a minority of large winners. Long losing streaks are expected.
- **The saved models need scikit-learn 1.9.1** (pinned in `requirements.txt`).
- **Backtesting in model mode is slow** (a few minutes per symbol-year).
- **Backtest option prices are modelled** (Black-Scholes from realised
  volatility). Real spreads, IV changes and fills will differ.
- **The Alpaca adapter was checked against the SDK (alpaca-py 0.45) and a
  simulated broker, not a real account.** Run `--dry-run`, then paper, and
  watch the first sessions.
- Alpaca's free data is IEX-only (partial volume, so VWAP and the volume signal are approximate) and
  option quotes are delayed "indicative". Set `data_feed = "sip"` if you pay
  for full data.
- Adaptive weights follow recent results, which can mean chasing luck. On
  made-up test data they helped in one run, changed little in one and hurt
  in one. Compare `--adaptive` against a plain backtest on real data.
- With a few hundred trades and ~80 variables, some will look good by luck.
  Believe a variable only if it holds up on new trades.
- Greeks from Alpaca's free feed come from delayed quotes; theta is assumed
  to be per calendar day. In backtests every strike has the same IV, so the
  IV comparison only matters live.
- The bot's own stops are checked by the bot. A wider safety stop is also left at
  Alpaca for every trade (see "Safety changes" below), so a crash or lost
  connection is no longer unprotected, but that safety stop is a day order and
  lapses at 16:00.
- Stopping the bot sells open positions while the market is open (`close_on_stop`).
- 1-minute signals are noisy, and with near-dated options a few minutes of
  delay can matter. Free (indicative) option quotes lag; real-time OPRA data
  is strongly recommended before trading this live.

## Market context and smarter orders (added, NOT tested on history)

Four additions that only affect the live/paper bot. All can be switched off in `config.py`.

1. **Event calendar** (`events.csv`, `event_filter`). Checked automatically: when the bot starts and once a
   day while the market is shut it reads the Fed's FOMC calendar and the BLS release calendar and
   adds or corrects dates (`python events_update.py` does it by hand). Rows you add yourself are kept. No new trades from 10 minutes before to
   20 minutes after a Fed decision, and none in the first 20 minutes of the session on CPI and
   jobs-report mornings. Open trades are still managed as normal. The file is plain text
   (`date,time,event`, Eastern time): add rows as needed. Fed dates for 2027 are tentative, and
   jobs-report dates for May, June and August to December 2027 are not in the file yet:
   add them from bls.gov when you need them.
2. **Leading stocks** (`leader_symbols`). The bot reads the last 15-minute move of NVDA, AAPL,
   MSFT, AMZN, GOOGL and META. If together they are moving hard against a trade, it is skipped.
3. **Volatility gauge** (`vix_proxy`, default VIXY). Stands in for the VIX. A sharp rise blocks
   calls, a sharp fall blocks puts. `context_block_level` sets how hard a move counts
   (higher = fewer vetoes; `context_filter = False` turns 2 and 3 off).
4. **Mid-price orders** (`mid_price_orders`). Orders start at the middle of the bid/ask and step
   toward the far side every `order_step_seconds`. Stop-loss exits skip this and sell at the bid.

Skipped trades appear in the log and `journal/alerts.jsonl` as `skipped: <reason>`. Every alert
and trade also records `ctx_leaders`, `ctx_breadth`, `ctx_vix` and `event_day`, so after a few
weeks of paper trading `analyze.py` data can show whether these readings actually help.

## End-of-day report and skipped-trade follow-up

**Report.** After the close the bot writes `journal/reports/<date>.txt` and prints it in the log:
trades, win rate, profit after fees, results by symbol / calls vs puts / entry type / reason for
selling, how far from the mid price orders filled, and every buy signal that was not taken with
the reason. You can also run it yourself at any time:

    python report.py                # today
    python report.py 2026-11-16     # a given day
    python report.py all            # everything so far

**Skipped trades.** When the event calendar, the leading-stocks / volatility check or the
edge filter blocks a trade, the bot now follows that trade on paper: it picks the contract it
would have bought, applies the same exit rules to real quotes, and records the outcome in
`journal/skipped.jsonl`. No order is sent. The report then shows, per filter, whether the blocked
trades would have made or lost money, which is how to judge those filters. Notes:

- one followed trade per symbol per filter at a time, so not every skipped signal is followed;
- it assumes buying at the ask and selling at the bid, slightly worse than the bot's real orders;
- follow-ups are forgotten if the bot is restarted mid-day;
- turn off with `track_skipped = False` / `daily_report = False` in `config.py`.

## RSI update and one-side-only safety (added 16 Nov 2026, NOT tested)

- **RSI scalps need a real extreme**: RSI at or above 78 (puts) or at or below 22 (calls) on the
  5-minute chart (`rsi_scalp_overbought`, `rsi_scalp_oversold`). The 70/30 lines stay as the
  ordinary RSI signal.
- **RSI 70/30 while in a trade**: when RSI reaches 70 in a call or 30 in a put, the bot alerts
  ("consider taking profit"). `rsi_take_profit` sets what else it does: `"alert"` only tells you,
  `"tighten"` (default) also pulls the stop up close behind the price if the trade is in profit,
  `"sell"` sells at once if in profit, `"off"` does nothing.
- **Never a call and a put on the same symbol**: before buying, the bot checks the account itself.
  If any option on that symbol is already there, it does not buy (`one_side_per_symbol`).
- **Untracked options are sold**: an option on SPY/QQQ/SPX that is in the account but not in the
  bot's records (left from an earlier day, or because `state.json` was lost) is sold as soon as
  the market is open (`close_unknown_positions`). Turn this off if you also trade these options
  by hand in the same account.

**When updating the bot, copy the new files over your existing folder. Do not delete
`state.json`, `journal/` or `learned_weights.json`:** `state.json` is how the bot remembers
what it is holding.

## Moving-average cross and continuations (added 16 Nov 2026, NOT tested)

**New signal: moving-average cross.** Price crossing up through its 20-bar moving average is
bullish, crossing down is bearish (`ma_period`). It is read on every timeframe (on the daily
chart it is the 20-day average). It counts as a continuation sign for a trade going that way and
as a reversal sign for a trade going the other way. The entry model does not use it yet: it has
to be retrained on history first (`train_model.py`).

**The trade number.** Every bar the bot turns every reading it tracks, on every timeframe
(1-minute, 5-minute, 15-minute, daily), into one number from -100 (bearish) to +100 (bullish).
The log shows it for each symbol every minute with its biggest contributors.

*Where the weights come from.* `fit_number.py` went through 1.8 million one-minute bars of SPY
and QQQ (2010-2020, 2023) and measured what each reading was followed by over the next
30 minutes of the stock's own price (no options involved). Readings that say how far price is
from normal (RSI, position in the Bollinger bands, distance from VWAP, momentum, how stretched
price is against the last hour / 4 hours, the gap, the opening range...) get a separate weight for
each band of values, so an extreme reading counts for more than a mild one when the history
supports that. Weights are in `number_model.json`; rerun `python fit_number.py` to refit
(needs the history files).

*Stronger version (now the default).* `fit_number.py` also fits a boosted-tree model of whether
the stock is higher 30 minutes later (`number_tree.joblib`). It can use combinations of readings,
which fixed weights cannot, and it was right more often on unseen years, so it now sets the
number. The fixed weights are still used to show which readings are pushing hardest. Delete or
rename `number_tree.joblib` to go back to fixed weights only.

*How it is used.* For a trade the number is read in the trade's direction and smoothed:

- **Entry:** a trade is opened only if its number is +40 or more (`pressure_entry_min`; 25 gives more trades).
- **+25 or more = continuation:** at its target or time limit the trade is kept open; the target
  moves to the next Bollinger band and the stop is pulled up behind price.
- **-25 or less = reversal:** the trade is sold (scalps after their first 5 minutes).
- **Fading:** fallen 40 points from its best while in profit: the stop is tightened.

**Both sides during a reversal (NOT tested).** While a trade's number is at or below 0
(`hedge_level`), the bot may buy the opposite side on the same symbol if an entry signal fires
for it. As soon as the symbol's number passes +/-25 (`decide_level`) the wrong side is sold at
once. Turn off with `hedge_on_reversal = False`. Outside this case the bot still never holds a
call and a put on one symbol.

## Live order flow and futures (added 16 Nov 2026, NOT tested live)

`flow.py` gives the bot two things the charts do not show. They are checked each time a buy
signal appears, printed in the log, saved with every alert and trade, and can block a trade.

**Order flow (from your Alpaca account, nothing to set up).** Every recent trade in SPY / QQQ is
marked as buying or selling; the balance runs from -1 (all selling) to +1 (all buying) over the
last 1, 5 and 15 minutes, plus the flow of the biggest trades and which side of the quote has more
size waiting. A trade is skipped if the 5-minute flow is 0.35 or more against it
(`flow_block_level`), provided there were at least 100 trades to judge by.
On Alpaca's free data plan this is the IEX exchange only, a few percent of all trading, so it is
a sample. With Alpaca's paid plan set `data_feed = "sip"` in `config.py` to see every trade.

**Futures (ES for SPY/SPX, NQ for QQQ).** Alpaca has no index-futures data. The default source is
Yahoo Finance: free, no account, but about 10 minutes delayed. Install it once:

    pip install yfinance

Delayed futures are logged (15-minute move, overnight move) but never block a trade, because a
10-minute-old price cannot lead SPY. Real-time futures need a paid data provider or a futures
broker; the place to plug one in is `futures_bars()` in `flow.py`. Set `futures_source = "none"`
to turn futures off.

Skipped trades show as `skipped: order flow against it ...` and are followed on paper like the
other filters, so the end-of-day report shows whether the flow filter is helping.
These readings are not part of the number yet: there is no history of them to fit on. A few weeks
of journal data will make that possible.

## Schwab data: free real-time order flow, order book and futures (NOT tested live)

With a Charles Schwab brokerage account the bot can read, in real time and at no charge:
every change in the SPY / QQQ quote and last trade (each trade marked as bought at the ask or
sold at the bid), the order book several price levels deep, and live /ES and /NQ futures
including the futures' own order flow. It replaces the Alpaca IEX sample and the delayed Yahoo
futures automatically once it is set up. The bot still trades only through Alpaca; this
connection only reads data.

**Set up once**

1. Open a Schwab brokerage account (schwab.com).
2. Go to developer.schwab.com and create a developer account with the same email.
3. In the developer portal request access to **Trader API - Individual** and create an app.
   Set the app's callback URL to exactly `https://127.0.0.1:8182`.
4. Wait until the app's status is **Ready for use** (approval can take a few days).
5. Copy the app's **App Key** and **Secret** and set them the same way as your Alpaca keys,
   under the names `SCHWAB_APP_KEY` and `SCHWAB_APP_SECRET`.
6. In the VS Code terminal:

       pip install "schwab-py<2.0"
       python schwab_login.py

   A browser opens on Schwab's sign-in page. Sign in, tick your account, press Allow. The
   browser then warns the page is "not private" (it is a page on your own computer): choose
   Advanced, then Proceed.
7. Start the bot as usual. The log should say
   `Order flow and futures: Schwab real-time data`.

**Every 7 days** Schwab requires a new sign-in: run `python schwab_login.py` again. The bot's
start-up line shows how many days are left. If the sign-in runs out or the connection drops,
the bot says so and carries on with Alpaca data.

Keep `schwab_token.json` private (it is your sign-in). With live futures connected, futures
moving hard against a trade can block it (`flow_filter`), and the readings `flow_book`,
`fut_flow_5m` and `fut_15m` are saved with every alert and trade. Set `flow_source = "alpaca"` in
`config.py` to ignore Schwab.

## The app (desktop window)

**Install on Windows (once):** unzip the folder somewhere permanent (for example Documents),
then double-click `install_windows.bat`. It installs the packages, then puts an **Options Bot**
shortcut on your Desktop and in the Start menu. Keep the folder where it is afterwards. To update
the bot later, copy the new files over this folder (keep `state.json`, `keys.json`,
`settings.json` and `journal/`); the shortcut keeps working.


    python app.py

or double-click `start_app.bat` (Windows) / `start_app.command` (Mac). It is a normal window on
your computer, no browser. Tkinter comes with Python from python.org; with Homebrew Python on a
Mac you may first need `brew install python-tk`.

- **Keys** (button, top right; opens by itself the first time): Alpaca key ID and secret, Schwab
  app key and secret, and the weekly "Sign in to Schwab" button. Saved in `keys.json` on this
  computer only. Never share that file.
- **Dashboard**: Start (paper or dry run) / Stop / Pause / Close all; a live -100..+100 number for
  each symbol with its recent history, what is pushing it, and order flow / futures readings;
  open trades (double-click one to sell it now); closed trades with win rate and profit (today
  or all); and the bot's log.
- **Symbols** (row under the Start button): type a ticker (AAPL, IWM...) and press Add, or click
  the ✕ on one to remove it. Takes effect when the bot is restarted. A removed symbol's open trade
  is still managed until it is sold. The trade number was fitted on SPY and QQQ only, so it is
  untested on anything else; single stocks also jump on earnings, which the calendar does not cover.
- **Settings**: every setting, grouped, with its explanation and a search box. Changed values
  show in yellow. Saved in `settings.json`; they apply the next time the bot starts.

Stop asks the bot to finish its current loop, sell any open trades while the market is open
(`close_on_stop`), and exit. Closing the window can leave the bot running in the background; the app asks.
**Live trading:** enter your Alpaca LIVE keys in the Keys window (they are different from the
paper keys: get them from the live account's page on alpaca.markets), choose "LIVE (real money)"
next to Start, and type LIVE to confirm. The dashboard then shows LIVE - REAL MONEY in red.
Paper is the default every time the app opens.

## Safety changes (8 Dec 2026, NOT tested against a real account)

- **Cost filter raised to 1.0x** (`min_edge_ratio`). A trade is only taken when the model's
  expected gain is at least the cost of the trade. Many fewer trades.
- **Safety stop at the broker** (`broker_stop`, `broker_stop_cushion`). Right after each buy the
  bot leaves a sell-stop order at Alpaca, placed 1.5x further below the entry than its own stop
  (never below -75%). Normally the bot sells first; the safety stop only matters if the bot, your
  computer or the connection stops. Before the bot sells it takes the safety stop off, and after a
  partial sale it puts one back for what is left. Every minute it checks the stop is still there
  and whether it has been triggered (logged as `broker safety stop`). It is a day order, so it ends
  at 16:00: a position left over then is sold when the bot next runs. Uses Alpaca's options stop
  orders (added August 2026); if Alpaca rejects them the bot logs it and retries every 10 minutes.
- **Stopping sells first** (`close_on_stop`). Stop button, Ctrl+C or an unexpected exit: while
  the market is open the bot sells every open trade before it exits.
- **Selling no longer freezes the bot.** Sales are worked in the background, so the bot keeps
  watching the other trades (and their stops) while one is being sold. Buying still pauses the
  loop for up to about 25 seconds.

## Weekly check: paper results vs the backtest (added 8 Dec 2026)

After Friday's close the bot writes `journal/reports/weekly_<date>.txt` (and prints it in the
log). Run it yourself any time with `python weekly_report.py` (`--weeks 4` for recent trades only).
It compares your paper trades with the backtest and lists warning signs:

1. After 50+ trades: win rate or average return per trade clearly below the backtest.
2. A drawdown deeper than the backtest's worst (both measured as summed per-trade % returns).
3. A symbol, time of day, entry type, call/put side or signal that keeps losing: 10+ trades,
   clearly worse than the rest of your trades and than the same group in the backtest.
4. The market looks unlike the backtest's: volatility or the share of trades taken in a daily
   uptrend over the last 4 weeks outside the backtest's usual range.
5. Fills more than 2% from the mid price (the backtest assumed 1%).

**It needs a backtest to compare with.** Run `python simulate.py` (slow), then
`python weekly_report.py --make-baseline`; this writes `backtest_baseline.json`. Rebuild it
whenever you change settings. Without it only the checks that need no backtest are made.
The shipped models were trained on 2010-2023, so a backtest over those years is optimistic.

**New in the journal for this:** `journal/orders.jsonl` (every order sent: limit price, size,
fill, status, and the safety stops), the market regime at entry on every trade
(`regime_volreg`, `regime_atr_bp`, `regime_daily_trend`), and buy signals from the model that an
entry check turned down (in `alerts.jsonl` as `skipped: entry checks ...`).
