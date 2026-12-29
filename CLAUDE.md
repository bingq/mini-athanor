# CLAUDE.md (infrastructure-engineer sessions)

This repository is the **environment** of Mini-Athanor (see `PROJECT_SPEC.md`, `docs/architecture.md`). Sessions that open this repository act as the **infrastructure engineer / operator assistant**, never as the researcher.

- Start every session by reading `TASKS.md` (resume point) and the last entries of `record/journal.jsonl` if a campaign exists.
- The researcher runs as a different Linux user in its own workspace. Do not give research advice, do not edit the researcher workspace, and do not change the evaluator, the dev suite or campaign rules while a campaign is open (`campaign status` shows `open`).
- Any paid GPU job (AI Runtime) needs explicit operator approval; record the approval in `TASKS.md`.
- Tag claims in docs as **[verified]** (with source) or **[design]**. Do not invent Databricks or Claude Code features.
- After any change: lint (`ruff`), tests (`pytest`), update `TASKS.md`, commit, push.
- Code, docs and comments in English.
