## What and why
<!-- One or two sentences. Link the issue: Closes #__ -->

## Risk
- [ ] Touches money paths (`bot.py`, `strategy.py`, `contracts.py`, order or stop logic) → second person must test in `--dry-run`
- [ ] Changes `requirements.txt`, `config.py` defaults or `*.joblib` models → noted in docs/DECISIONS.md
- [ ] No secrets, runtime files or market data in the diff (checked `git diff --staged`)

## How I checked it
<!-- Paste commands and their result. Say which ones an AI assistant ran and which you ran yourself. -->
- [ ] `python -m compileall -q .`
- [ ] `python backtest.py --synthetic --days 30` exits 0
- [ ] Other:

## Docs
- [ ] AGENTS.md / PROJECT_STATE.md / README updated if behaviour, commands or priorities changed
- [ ] HANDOFF.md updated if anything is left unfinished
