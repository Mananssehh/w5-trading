# 4. How we collaborate (two people, GitHub)

Everything here is **[RECOMMENDED]**. Lines marked **(change)** differ from how Manansseh works today
(single person, Claude edits a project copy, dated backup folders, files copied to the Mac by hand).

## 4.1 Choosing tasks and owners (change)
- All work is a **GitHub Issue** in the repo. Title = outcome ("Fix README scalp-exit description").
- Exactly one **assignee** per issue = the owner. Unassigned issues are free to take: assign yourself, then start.
- Optional: a GitHub Project board with columns Todo / In progress / In review / Done. Skip it until you have more than ~10 open issues.
- Big or risky items (anything touching orders, stops, sizing, models, dependencies) get a short plan in the issue
  first and a 👍 from the other person before code.

## 4.2 Branches (change)
- `main` always runs. Nobody commits to `main` directly.
- Branch per issue: `<initials>/<issue#>-<short-name>`, e.g. `mk/12-readme-scalp-exit`.
- AI assistants work on that branch too. Claude Code cloud sessions push to their own `claude/...` branch; open the PR from it.
- Delete the branch after merge.

## 4.3 Shared files, dependencies, schemas
| File type | Rule |
|---|---|
| `config.py` defaults, `strategy.py`, `bot.py`, `contracts.py` (money paths) | Say so in the issue before starting; only one open PR touching them at a time |
| `requirements.txt` | Own PR, reason in DECISIONS.md; both reinstall after merge (`pip install -r requirements.txt`) |
| `*.joblib` models | Own PR, never mixed with logic changes; note training data range and command |
| State/journal formats (`state.json`, `journal/*.jsonl`): the "schema" | Change only with backward-compatible reads, and note it in the PR; there is no database or migration tool |
| `AGENTS.md`, `docs/*`, `HANDOFF.md` | Anyone, any PR; keep edits in the same PR as the change they describe |

## 4.4 Pull requests and review (change)
1. Push early; open a **draft PR** as soon as there is something to see.
2. Fill in the PR template (risk checkboxes, checks you ran, who ran them).
3. Mark ready, request the other person as reviewer.
4. Reviewer reads the diff, pulls the branch and runs the checks if the PR touches money paths.
   Using your own AI to review is encouraged ("Review this diff against AGENTS.md"); it does not replace your review.
5. Reviewer approves or comments within one working day. Author resolves comments.
6. **Squash-merge** by the author after approval. Merge commit title = PR title.

Exception: docs-only PRs (no `.py`, no `requirements.txt`) may be merged by the author after 24 hours without review.

## 4.5 Checks before merging
Minimum today (manual, in the PR):
```bash
python -m compileall -q .
python backtest.py --synthetic --days 30     # exits 0
```
Plus, for money paths: a `--dry-run` session during market hours by the runtime owner.
Next step (later task, needs approval): a GitHub Actions workflow running the two commands on every PR.

**Branch protection:** because w5-trading is public, GitHub Free can enforce rules on `main` (require a pull
request, require an approval, block force-pushes) with a ruleset under Settings → Rules. Private repos would need
GitHub Pro or Team for this. [CONFIRMED, GitHub docs on rulesets] Turning it on is a repo-settings change for
the owner to make; until then, "no direct pushes to `main`" is a convention.

## 4.6 Staying current and resolving conflicts
```bash
git switch main && git pull                 # start of every session
git switch -c mk/12-readme-scalp-exit       # new work
# ...while working, if main moved:
git fetch && git rebase origin/main         # or: git merge origin/main if you prefer; pick one and stick to it
git push --force-with-lease                 # only on your own branch, after a rebase
```
Conflict: the branch owner resolves it, runs the checks again, and asks the person who wrote the other change if
the right answer is unclear. Never force-push `main` or someone else's branch.

## 4.7 Deployments (change, made explicit)
- "Deployment" here = updating the code on the **runtime machine** (the runtime owner's computer) and restarting the bot.
- **Runtime owner: Manansseh.** Only the runtime owner deploys, and only from `main`:
  ```bash
  cd <your w5-trading folder> && git pull && source .venv/bin/activate && pip install -r requirements.txt
  python bot.py --dry-run     # or restart the app
  ```
  This replaces copying files by hand and dated backup folders: git history is the backup.
- Never deploy with open positions; check `python control.py status` first.
- Record what was deployed: tag `deploy-YYYY-MM-DD` on the commit, or a line in PROJECT_STATE.md.
- Live trading is out of scope for both people until a DECISIONS.md entry approved by both says otherwise.

## 4.8 Leaving work for the other person (or their AI)
1. Push your branch (draft PR is fine).
2. Update `HANDOFF.md` on that branch: goal, done, next exact step, checks run, blockers, "do not touch".
3. Comment on the issue: "Handoff written, PR #__". Reassign the issue if the other person should take it.
4. The next person tells their assistant: "Read AGENTS.md, docs/PROJECT_STATE.md and HANDOFF.md on branch X, then
   continue from 'Not done / next step'."

## 4.9 Cadence
- Weekly 15-minute sync: walk the open issues and PRs, update owners and PROJECT_STATE.md priorities.
- Monthly: ask an assistant to compare AGENTS.md and docs/PROJECT_STATE.md with the code and list anything stale.
