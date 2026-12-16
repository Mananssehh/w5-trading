# Onboarding — w5-trading

Goal: from nothing to a working dry run in about 30 minutes, without anyone else's keys.
Commands are for macOS/Linux; Windows equivalents are in brackets.

## 0. Accounts and access you need

| What | How to get it | Who acts |
|---|---|---|
| GitHub account | github.com | You |
| Push access to `Mananssehh/w5-trading` (public: anyone can read it) | Manansseh adds your GitHub username as a collaborator; accept the email/notification | Manansseh, then you |
| Alpaca **paper** account and keys | Sign up at alpaca.markets → Paper trading → API Keys → Generate. Free. Your own, never shared | You |
| Schwab Trader API (optional) | developer.schwab.com app + a Schwab brokerage account; approval can take days | You, optional |
| AI tools | Your own Claude / Cursor (Grok Build) / ChatGPT accounts. Nothing is shared at account level | You |

Not needed: Alpaca live keys, Manansseh's keys, any paid data plan.

## 1. Software

| Software | Version | Check |
|---|---|---|
| Python | 3.12 (what the runtime Mac uses; 3.13 also verified on 14 Dec 2026) | `python3 --version` |
| Tkinter (desktop app only) | comes with python.org installers; Homebrew: `brew install python-tk@3.12` | `python3 -c "import tkinter"` |
| Git | any recent | `git --version` |
| Editor | Cursor / Grok Build, VS Code, or Claude Code | — |

## 2. Clone and install

```bash
git clone https://github.com/Mananssehh/w5-trading.git
cd w5-trading
python3 -m venv .venv
source .venv/bin/activate            # [Windows: .venv\Scripts\activate]
pip install -r requirements.txt
```

Verified on 14 Dec 2026 with: alpaca-py 0.45.0, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, joblib 1.6.0,
yfinance 1.8.0, schwab-py 1.6.0. `scikit-learn` must stay 1.9.1 (the saved models need it).

## 3. Configure (placeholders only)

```bash
cp .env.example .env                 # then paste YOUR paper keys into .env
set -a; source .env; set +a          # load them into this terminal
```

Or open `python app.py` → Keys and paste them there (saved to `keys.json`, which git ignores).
Leave every LIVE field empty.

## 4. Data (optional; nothing is in git)

There is no database. Backtests read CSV files from `data/<SYMBOL>_<year>.csv` (`timestamp,open,high,low,close,volume`).

- No data needed for the smoke test (`--synthetic` makes up prices).
- Free, older data: `python get_data.py 2018 2020` (index CFD prices from public GitHub repos).
- Real SPY/QQQ bars with your own Alpaca keys: `PYTHONPATH=. python research/get_data_alpaca.py 2024 2026` (research scripts import the bot modules, so run them from the repo root with `PYTHONPATH=.`) (5-15 minutes).
- Do not copy data files between people or into AI chats (see docs/DECISIONS.md D-007).

## 5. Check that it works

```bash
python -m compileall -q . && echo OK          # 1. syntax: prints OK
python backtest.py --synthetic --days 30      # 2. exits 0 in ~15 s; "No trades." is normal with the 1.0x cost filter
python bot.py --dry-run                       # 3. needs keys; logs signals; sends no orders. Ctrl+C to stop
python app.py                                 # 4. window opens; choose Dry run, Start, then Stop
```

You are set up when 1 and 2 pass. 3 and 4 need your paper keys and are best run during market hours
(9:30-16:00 New York). **Do not run `python bot.py` without `--dry-run`** unless you are the runtime owner
named in `docs/PROJECT_STATE.md`.

## 6. Lint, tests, build

None exist yet. Adding a minimal test and a CI check is on the priority list. There is no build or deployment:
the bot runs on the runtime owner's computer.

## 7. Tell your AI assistant about the project

Open the repo in your tool and paste the starter prompt from `docs/STARTER_PROMPT.md`.
Claude Code and Cursor/Grok Build read `AGENTS.md` automatically; in ChatGPT, upload `AGENTS.md`,
`docs/PROJECT_STATE.md` and `HANDOFF.md` to the project.

## Troubleshooting

- `ModuleNotFoundError: tkinter` → install Tkinter (step 1).
- Model load warnings or errors → check `pip show scikit-learn` says 1.9.1.
- `401 Unauthorized` from Alpaca → keys not loaded in this terminal, or live keys used against paper.
- `schwab_login.py` says set keys first → Schwab is optional; skip it.
