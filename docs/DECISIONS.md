# Decisions — w5-trading

Newest last. One entry per decision: date, decision, why, who approved. Never edit an old entry; add a new one
that supersedes it.

| ID | Date | Decision | Why | Approved by |
|---|---|---|---|---|
| D-001 | 2026-12-08 | Cost filter `min_edge_ratio` 0.15 → 1.0 | Below 1.0 the model's own maths expects a loss after costs | Manansseh |
| D-002 | 2026-12-08 | Broker-side safety stop after each buy (`broker_stop`), sell all on Stop/exit (`close_on_stop`), sells in background threads | Open trades were unprotected if the bot or computer stopped; selling froze monitoring | Manansseh |
| D-003 | 2026-12-08 | Weekly paper-vs-backtest report and `journal/orders.jsonl` | Catch drift between paper results and backtest early | Manansseh |
| D-004 | 2026-12-09 | No live money | Walk-forward and 2024-26 out-of-sample tests found no edge | Manansseh |
| D-005 | 2026-12-09 | Add paper-only `overnight_paper.py` | Only simple idea that survived walk-forward + final exam (as shares) | Manansseh |
| D-006 | 2026-12-09 | Alpaca keys via environment variables on the runtime machine, no `keys.json` there | Keep secrets out of files that could be copied | Manansseh |
| D-007 | PENDING | Market data from Alpaca stays on the machine that downloaded it; AI tools get code and synthetic data only | Alpaca data terms are unresolved for AI/cloud processing and redistribution | Needs both owners |
| D-008 | 2026-12-16 | Code lives in the **public** GitHub repo `w5-trading`; `main` protected by convention (a ruleset can enforce it on a public repo); squash-merge PRs | Two people, one source of truth; public by owner choice | Manansseh |
