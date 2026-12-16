Intentionally empty. Cursor / Grok Build reads AGENTS.md in the project root on its own.
Add a rule file here only if the editor stops picking AGENTS.md up. If you do, use an .mdc file
(plain .md files in this folder are ignored) and keep it to a pointer:

    ---
    description: Project rules
    alwaysApply: true
    ---
    Follow AGENTS.md and docs/STANDARDS.md in the repository root. They win over this file.
