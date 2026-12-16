# AGENTS.md — w5-trading (options bot)

The single source of truth for people and AI assistants working in this repository.
Claude Code, Cursor/Grok Build and Codex read this file automatically; ChatGPT gets it as a project file.
Keep it short and current. Change it in a pull request like any code.

## Read first, in this order

1. This file.
2. `docs/PROJECT_STATE.md`: current status, priorities, known issues, exact next action.
3. `HANDOFF.md`: what the last person left unfinished.
4. `docs/DECISIONS.md` before changing strategy, risk or broker code.
5. `docs/STANDARDS.md`: rules shared by all our projects.

## What this project is

A Python desktop app and bot that trades long SPY/QQQ/SPX options (1-5 days to expiry) through Alpaca.
Paper account by default. Walk-forward tests (Dec 2026) found **no out-of-sample edge**, so the bot is a
research and paper-trading tool, not a money maker. `overnight_paper.py` is a separate paper-only runner for
the one idea that survived testing (overnight hold above the 200-day average, shares only).

## Architecture (one line per file that matters)

- `config.py` all settings (dataclass); `settings.json` overrides them from the app.
- `signals.py`, `mtf.py`, `quant.py` indicators and model inputs; `direction.py` + `*.joblib` entry models.
- `strategy.py` entry/exit/sizing rules shared by backtest and live. Change here, both change.
- `contracts.py` option selection from greeks; `backtest.py` backtester with modelled option prices.
- `bot.py` live loop on Alpaca; `app.py` Tkinter window; `control.py` manual pause/close.
- `journal.py`, `weekly_report.py`, `report.py`, `analyze.py` logs and reports.
- `schwab_feed.py`, `schwab_login.py`, `flow.py` optional Schwab real-time data.
- `research/` walk-forward and strategy research scripts + results (run from the repo root with `PYTHONPATH=.`); `stockedup_tracker/` separate paper-only YouTube-call tracker (extra packages in its README).

## Commands

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m compileall -q .                              # syntax check, no network
python backtest.py --synthetic --days 30               # smoke test on made-up data, no keys
python bot.py --dry-run                                # needs paper keys in env; logs signals, sends no orders
python app.py                                          # desktop app
```

There is no automated test suite yet. "Done" means: compileall passes, the synthetic backtest exits 0,
and any change to `strategy.py`, `contracts.py` or `bot.py` was also run in `--dry-run` during market hours
by the person who owns the runtime (see Constraints).

## Constraints (hard rules)

- **Never enable real money.** Do not add, change or run anything with `--live`, `ALLOW_LIVE_TRADING`, or live
  keys unless both owners approved it in writing in a PR. Paper is the default and must stay the default.
- **Secrets:** never read, print, commit or paste `keys.json`, `schwab_token.json`, `.env`, or the values of
  `APCA_*` / `SCHWAB_*` variables. Use `.env.example` for names only.
- **One runtime per Alpaca account.** Only the runtime owner (see `docs/PROJECT_STATE.md`) runs `bot.py`
  without `--dry-run` against the shared paper account. Each person uses their own paper keys for their own runs.
- **Private is not a secret store.** Never commit keys, account numbers, broker statements, real trade journals
  or licensed market data. Removing a file later does not remove it from history, and the repo could be shared
  or made public one day.
- **Never commit runtime files or market data:** `state.json`, `settings.json`, `journal*/`, `data/`, logs.
- `scikit-learn==1.9.1` is pinned because the saved models need it. Do not bump it without retraining.
- Live stops are checked only at 1-minute bar close; backtests fill inside the bar. Treat backtest results as optimistic.
- Do not retrain or replace `*.joblib` models in a PR that also changes logic.
- Market data from Alpaca stays on the owner's machine; AI tools get code and synthetic data only
  (see `docs/DECISIONS.md` D-007, pending confirmation).

## Conventions

- Python 3.12, standard library + `requirements.txt` only. New dependency = its own PR, noted in DECISIONS.md.
- New settings go in `config.py` with a one-line plain-English comment.
- Write state files atomically (`.tmp` then `os.replace`).
- User-facing text and README: plain language. New features get a README section marked "NOT tested live" until they are.
- Small PRs. One purpose per branch.

## Leaving a handoff

Before you stop with unfinished work, update `HANDOFF.md` (template inside) and push your branch, even if it
is a draft. If you are an AI assistant, write the handoff when asked to stop or when the user says "handoff".
