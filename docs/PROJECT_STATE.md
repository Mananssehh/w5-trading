# Project state — w5-trading

Updated: 2026-12-14 by Manansseh (draft written with Claude). Update this file in the same PR as any change
to status, priorities or known issues.

## Status in one paragraph
Paper / dry-run only. The strategy has no measured edge out of sample: shipped models on 2024-26 lost about
8.8% a year at the 0.15 cost filter, and every symbol-year lost; retrained walk-forward models also lost.
The cost filter is now 1.0x, so the bot takes very few trades. The overnight-hold runner (`overnight_paper.py`)
is the only idea that passed testing (+10.6%/yr on 2024-26 as shares, max drawdown -9%, vs buy-and-hold +16.5%,
-21%) and has only been tested against a fake broker.

## Owners
| Area | Owner | Backup |
|---|---|---|
| Runtime: the machine that runs `bot.py` / `overnight_paper.py` against the shared paper account | Manansseh | — |
| Strategy, models, research | Manansseh | Partner |
| Repo hygiene, CI, docs | Partner (proposed) | Manansseh |

## Current priorities
1. Import the bot code into this repo and run the first joint task.
2. First paper run of `overnight_paper.py` against Alpaca paper; check fills and journal.
3. Decide whether options_bot continues as research only, or is archived in favour of the overnight runner.

## Known issues
- README and code disagree on the scalp 5-minute-reversal exit (code is the truth until fixed).
- Live stops/targets are checked only at 1-minute bar close; the backtest fills inside the bar.
- Backtest option prices are modelled (Black-Scholes from realised vol), not real quotes.
- Broker safety stops are day orders and lapse at 16:00; leftover positions are sold on the next run.
- Alpaca options stop orders (added Aug 2026) have not been checked on a real paper account.
- Shipped models were trained on 2010-2023; backtests over those years are optimistic.
- No automated tests.

## Exact next action
Review and merge these docs, import the bot code from the runtime machine, invite the partner, and run the
first joint task.
