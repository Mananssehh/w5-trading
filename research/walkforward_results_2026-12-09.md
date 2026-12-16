# Is the options bot profitable? Walk-forward backtest, 9 Dec 2026

**Short answer: no edge out of sample.** With models that never saw the test years, the bot loses money. The
profitable-looking results only show up when the models have already seen the years being tested (overfitting).

## Method
- Data: free 1-minute S&P 500 / Nasdaq 100 index CFD bars (get_data.py), scaled to SPY ~650 / QQQ ~600.
  Test years 2017, 2018, 2019, 2020 (Jan-May only), 2023 (Feb-Sep only). No data for 2021-22 or 2024-26.
- Out-of-sample: direction model (wf_models/B.joblib) and trade-number tree (number_tree_2016.joblib) trained on 2010-2016 only.
- In-sample comparison: the shipped models (trained on all years incl. the test years).
- Each symbol-year is a separate $25,000 account with the bot's real sizing ("account"), and also 1 contract per trade,
  no daily loss limit ("fixed1"). Costs: 1% slippage per fill + $0.05/contract per side. Options priced with
  Black-Scholes from realised volatility (no real quotes).
- Script: wf_eval.py in this folder (run from the bot folder after optimize.py cache, research_edge.py extract,
  walkforward.py preds, fit_number.py).

## Results (10 symbol-years, totals)
| Models | Cost filter | Trades | Win rate | Avg return/trade | Net P&L ($25k acct each) | Avg yearly return | Worst drawdown | Losing years |
|---|---|---|---|---|---|---|---|---|
| Out-of-sample | 1.0x (current) | 12 | 42% | +24% | +$565 | +0.2% | -1.2% | 3 of 7 with trades |
| Out-of-sample | 0.15x (old) | 1,966 | 38% | -0.7% | -$18,519 | -7.4% | -20.5% | 10 of 10 |
| Out-of-sample | off | 2,790 | 37% | -1.4% | -$34,890 | -14.0% | -26.9% | 10 of 10 |
| In-sample (shipped) | 1.0x (current) | 10 | 80% | +15% | +$425 | +0.2% | -0.5% | 0 |
| In-sample (shipped) | 0.15x (old) | 1,761 | 48% | +4.5% | +$42,621 | +17.0% | -7.2% | 1 of 10 |

## What it means
- Same years, same rules: shipped models show +17%/yr and 48% wins; honest models show -7%/yr and 38% wins.
  The gap is overfitting: the shipped models memorised the test years.
- Current settings (1.0x cost filter) trade about 12 times in ~5 years. Too few to judge; effectively the bot does nothing.
- Bigger "confident" positions lose more than 1-contract trades, so confidence sizing doesn't help either.
- Results are likely optimistic: real implied volatility is usually above realised, so real options cost more than modelled.

## Step 3: do the signals predict direction at all? (edge_test.py)
Train 2010-2016, test 2017-2020 + 2023. Each rule takes its most extreme 10% of bars each way (cut-offs set on
training years) and is scored on the stock's next-60-minute move, in basis points (1 bp = 0.01%).

| Rule | Avg bp per signal | Right | t (daily) | Per year |
|---|---|---|---|---|
| Bot's entry model | +1.85 | 51.4% | +4.6 | 2017 +0.4, 2018 +3.3, 2019 +1.4, 2020 +5.5, 2023 -2.0 |
| Bot's trade number | +2.72 | 53.3% | +5.5 | 2017 +0.2, 2018 +3.6, 2019 +1.8, 2020 +12.1, 2023 -1.6 |
| Small model, 13 inputs | +1.73 | 51.0% | +2.0 | |
| Linear model, all inputs | +1.21 | 51.5% | +0.3 | |
| Momentum baseline | -0.06 | 49.6% | | |
| Mean-reversion baseline | +0.29 | 50.7% | | |
| Coin flip | +0.04 | 49.6% | | |
| Always long | +0.19 | 53.4% | | |

- There is a real but tiny signal: the models beat every baseline, statistically (t ~5).
- It is about 2-3 bp per hour, while a 1-5 day option needs ~6-10 bp just to break even. Options can't capture it.
- A third of it comes from Jan-May 2020 (Covid crash), and it was negative in 2023, the most recent year tested.
- At share-trading costs (~1-2 bp) it is roughly break-even. Worth re-checking on 2024-2026 real ETF data
  (get_data_alpaca.py) before anything else.

## Re-test on real SPY/QQQ data, 2016 to Dec 2026 (Alpaca SIP 1-minute bars)
Same costs and method. $25k account per symbol-year, bot's real sizing.

| Test | Symbol-years | Trades | Win rate | Net P&L | Avg yearly return | Worst drawdown | Losing |
|---|---|---|---|---|---|---|---|
| Shipped bot, current settings (1.0x filter), 2024-26 | 6 | 6 | 33% | +$136 | +0.1% | -0.6% | 3 of 6 |
| Shipped bot, 0.15x filter, 2024-26 | 6 | 1,345 | 35% | -$13,213 | -8.8% | -20.1% | 6 of 6 |
| Shipped bot, filter off, 2024-26 | 6 | 2,080 | 35% | -$26,645 | -17.8% | -25.4% | 6 of 6 |
| Retrained to 2021, 0.15x, 2022-23 | 4 | 908 | 34% | -$11,979 | -12.0% | -18.8% | 4 of 4 |
| Retrained to 2023, 0.15x, 2024-26 | 6 | 1,249 | 36% | -$10,686 | -7.1% | -19.1% | 6 of 6 |

The shipped models were trained on data up to 2023, so 2024-2026 is a clean out-of-sample test of the bot as it is.

Direction edge on held-out years (bp of the stock's move in the next 60 min, strongest 10% of readings):
- 2022-23 (trained to 2021): entry model +0.4, trade number +0.4, momentum baseline +2.6, coin flip 0.0.
- 2024-26 (trained to 2023): entry model +0.1, trade number +0.4, small model +1.0, linear +1.2, momentum +0.6.
- Shipped models on 2024-26: entry model +0.2, trade number -0.6.
None are statistically distinguishable from zero, and none beat the plain momentum baseline. The 2-3 bp edge seen on the
old 2017-2023 CFD data is gone on real, recent ETF data.

## Conclusion
No version of the bot's signals has an edge on real 2022-2026 data, before or after option costs. Every options
backtest at a usable trade frequency lost money in every symbol-year. The 1.0x cost filter only "works" by not trading.
