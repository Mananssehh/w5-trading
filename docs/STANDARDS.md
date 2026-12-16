# Shared standards (all our projects)

Version: 0.1 (draft, 2026-12-14). Canonical copy: the `dev-standards` repo (proposed). Each project keeps an
identical copy at `docs/STANDARDS.md`; update it there first, then copy it into each repo in a PR titled
"standards: vX.Y". Project-specific rules go in that project's `AGENTS.md`, never here.

## 1. Safety and money
- Anything that can move money (orders, live keys, transfers, production data) is off by default and needs two
  explicit switches plus written approval from both owners in a PR.
- Paper / sandbox / staging first. Production changes have one named owner per project (see PROJECT_STATE.md).
- AI assistants never run commands that place orders, deploy, delete data or rotate keys. A human runs them.

## 2. Secrets and data
- Secrets live in environment variables, the OS keychain, or gitignored files. Never in git, issues, PRs,
  chat prompts, screenshots or logs. `.env.example` lists names with empty values.
- Each person has their own keys and accounts. Never share a key; invite each other instead.
- If a secret leaks: rotate it first, then tell the other person, then clean up.
- Licensed market data stays on the machine that downloaded it. Give AI tools code and synthetic data.
- A repo is not a secret store, and a public one is readable by anyone. Read `git diff --staged` before every commit.

## 3. Repository files every project has
`README.md` (what it is, how to run), `AGENTS.md` (single source of truth for people and AI),
`CLAUDE.md` (only `@AGENTS.md`), `docs/PROJECT_STATE.md`, `docs/DECISIONS.md`, `docs/ONBOARDING.md`,
`docs/STANDARDS.md` (this file), `HANDOFF.md`, `.env.example`, `.gitignore`, `.github/pull_request_template.md`.

## 4. Code
- Match the existing style of the file you are in. Small functions, plain names, comments that say why.
- Pin dependencies that saved artifacts rely on; add a dependency only in its own PR with a reason.
- Every bug fix comes with a check that would have caught it, when one is practical.
- Claims of "works" name the command and its result, and who ran it (person or which AI).

## 5. Evidence labels
Use these in PRs, handoffs and state files when it matters who checked something:
VERIFIED (I ran or read it myself) · AI-REPORTED (an assistant says it ran it) · USER-REPORTED ·
ASSUMED · OPEN.

## 6. Working together
- One task = one issue = one owner = one branch = one PR. See `docs/WORKFLOW.md`.
- `main` always runs. Nobody pushes to `main` directly.
- Before you stop with unfinished work: push the branch, update `HANDOFF.md`.
- Weekly 15-minute sync: what merged, what is open, who owns what next, update PROJECT_STATE.md priorities.

## 7. AI assistants
- Assistants read `AGENTS.md` and follow it over their own defaults.
- Ask the assistant to plan before large edits, show the diff, and run the project's checks.
- An assistant's review counts as a second opinion, not as the human review a PR needs.
- Keep tool-specific files tiny pointers to AGENTS.md so guidance does not drift.
