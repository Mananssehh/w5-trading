# Starter prompt (paste into Cursor/Grok Build, Claude Code or ChatGPT)

Works as a first message in any of the three. In ChatGPT, also upload `AGENTS.md`, `docs/PROJECT_STATE.md`,
`docs/DECISIONS.md` and `HANDOFF.md` (or paste them), because ChatGPT cannot open the repo by itself.

---

```text
You are helping me work on the repository I have open: w5-trading.
I share it with one other developer. We both use AI assistants, so the repository files are the source of truth,
not chat history.

1. Read, in this order: AGENTS.md, docs/PROJECT_STATE.md, HANDOFF.md, docs/DECISIONS.md, docs/STANDARDS.md.
   If you cannot open a file, tell me which one and ask me to paste it. Do not guess its content.
2. Then reply with, in under 200 words:
   - what the project does and its current status
   - the hard constraints you must follow (especially anything about money, live trading, secrets and data)
   - the commands to install, run and check it
   - the open work in HANDOFF.md and the "Exact next action" in PROJECT_STATE.md
   - anything in those files that looks stale or contradicts the code
3. Wait for me to pick a task. For the task:
   - Work on a branch named <my initials>/<issue number>-<short-name>. Never commit to main.
   - Propose a short plan before editing more than one file or any file listed as a money path in AGENTS.md.
   - Keep changes small and in the existing style. No new dependencies without asking.
   - Never read, print or ask for secret values (.env, keys.json, tokens, API keys). Variable names are fine.
   - Never run commands that place orders, use live keys, deploy, or delete data. Tell me the command instead.
   - Run the checks listed in AGENTS.md and show me the exact output. Say clearly what you ran yourself and what
     you are assuming.
   - If behaviour, commands or priorities change, update AGENTS.md / docs/PROJECT_STATE.md in the same change.
4. When I say "handoff", or before we stop with unfinished work: update HANDOFF.md using its template
   (goal, done, exact next step, checks run, blockers, do-not-touch), then show me the diff and the
   PR description you suggest.
```

---

Short version for later sessions:

```text
Read AGENTS.md, docs/PROJECT_STATE.md and HANDOFF.md. Summarise the open work in five lines, flag anything stale,
then continue from HANDOFF.md's next step on its branch. Follow AGENTS.md's constraints.
```
