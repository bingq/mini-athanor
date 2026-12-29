# Mini-Athanor architecture (Version 1)

Status: design, 2026-12-29. Every statement is tagged **[verified]** (checked in this environment or in official docs, with the source) or **[design]** (our choice or assumption, not yet tested).

## 1. What we copy from Athanor, and what we do not

Athanor (Zhou et al., arXiv:2610.21055, 2026) has three principles (Section 3.3, Appendix A):

1. **Separate research decisions from execution.**
   - The researcher chooses recipes; the environment runs them.
   - The environment "does not choose a direction, approve an experiment, or interpret a result" (Section 3.2).
2. **Externalize the research state.**
   - The record has four parts: a journal (one line per accepted request and per state change), lineage, transcripts, and workspace history.
   - "A request's journal line is written first, before the request starts anything" (Appendix A).
3. **Keep the loop productive.**
   - Jobs belong to the environment, not the agent session.
   - Results are pushed into the session when they arrive.

We keep all three. We do not copy:
- the team of four agents
- 8-GPU nodes
- the verl, GRPO and mergekit starter code
- the six-capability suite

**Official code [verified 2026-12-29]:** the paper calls Athanor "open" but gives no code link. A GitHub search for Athanor post-training repositories returned nothing, and Hugging Face Papers lists no repository for 2610.21055. **We build from scratch** and reuse our own STaR rebuild (`mini-star`, intact locally and on GitHub).

## 2. Roles and the trust boundary

| Role | Who | Can do | Cannot do | How it is enforced |
|---|---|---|---|---|
| Operator | the operator, plus the infrastructure-engineer Claude session | Everything: campaign config, budget, evaluator, held-out suite, start and stop | Give research advice during a campaign | Process (operator commands are journaled) |
| Environment | A controller process owned by the operator Linux user | Submit and cancel AI Runtime jobs, run the frozen evaluator, write the journal, enforce the budget | Make research decisions | Code: no research logic in the controller |
| Researcher | Claude Code under the operator's user, in a restricted, sandboxed session (`infra/researcher_session.py`; operator decision 2026-12-29). A separate Linux user `mar-researcher` was built and passed 19/19 OS checks, but it cannot run Claude Code here: the host's managed Claude Code policy applies to every user and depends on the operator's home | Read and write its own workspace, read results and events, write job requests | Read the held-out suite, change the evaluator or the record, hold Databricks credentials | **OS file permissions [design]**. The Claude Code docs say "Bash sandboxing isn't a security boundary" and deny rules do not stop `python -c "open(...)"` (code.claude.com permissions and sandboxing pages, checked 2026-12-29), so prompts and permission rules alone are not enough |

[verified] On this machine (Ubuntu, kernel 7.0), `sudo` works and `docker`, `bwrap` and `socat` are installed, so a separate user or a container is possible. The spec puts the researcher on the operator's Mac. The Mac has no equivalent OS boundary set up here, so V1 runs the researcher on this Linux box (operator decision, 2026-12-29).

The researcher never holds Databricks credentials. It writes a request file, and the controller, running as the operator, uploads the researcher's committed code and submits it. This one rule gives four guarantees:
- The training code that ran is exactly a git commit of the research workspace, which the controller records.
- The researcher cannot start jobs that bypass the budget.
- The researcher cannot read Databricks-side data directly.
- The held-out suite never leaves the operator's directory until the operator scores it.

## 3. Components

```
 researcher (Linux user mar-researcher)          operator (Linux user <operator>)
 ┌───────────────────────────────┐               ┌──────────────────────────────────────────┐
 │ Claude Code session           │               │ controller (daemon, no LLM)              │
 │  workspace/ (git)  notes/     │  requests/ ──▶│  - validates request, journals it FIRST  │
 │  miniathanor CLI ─────────────┼──────────────▶│  - budget check, queue (1 GPU)           │
 │  Monitor: tail -F events      │◀── events ────│  - code snapshot = git archive <commit>  │
 │  reads results/ (read-only)   │◀── results ───│  - databricks air run / get / cancel     │
 └───────────────────────────────┘               │  - after train: frozen eval job          │
                                                 │  - copies dev results back; journals     │
                                                 │ record/ (git, pushed to private GitHub)  │
                                                 │ heldout/ (0700, never uploaded until end)│
                                                 └───────────────┬──────────────────────────┘
                                                                 │ CLI (operator profile)
                                          Databricks AI Runtime (serverless GPU, 1x A10)
                                          workspace folder: checkpoints, run outputs
                                          MLflow: one run per job (automatic)
```

### 3.1 Controller (environment loop) [design]

The controller is a single Python process started by the operator with `setsid nohup`, so it survives any Claude session. Every N seconds (default 60) it:

1. Reads new request files.
2. Validates each one: schema, budget, a parent checkpoint that exists, and a decontamination scan of the code snapshot.
3. Appends a `request` line to the journal before acting.
4. Launches the next queued job when no GPU job is running.
5. Polls `databricks air get` for active runs and journals each state change.
6. On a finished training run: registers the checkpoint and its lineage, and queues a dev evaluation if the request asked for one.
7. On a finished evaluation: copies the scores and per-item answers into `results/`.
8. Writes one line to `events.jsonl` for the researcher.
9. Commits and pushes the record.

The controller is stateless between ticks: all state is rebuilt from the journal, so a restart is safe.

### 3.2 Jobs on AI Runtime

- [verified] Jobs are submitted with `databricks air run --file <yaml>` (CLI v1.33.0 here). The run continues on Databricks regardless of local processes.
- [verified] `air get`, `air logs` and `air cancel` exist.
- [verified] `--dry-run` validates a config without starting a GPU.
- [verified] `--idempotency-key` deduplicates submissions.
- [verified] `max_retries` defaults to 3, so we set it to 0.
- [verified] `timeout_minutes` is per attempt.
- [verified] Each run gets an MLflow run and `MLFLOW_RUN_ID`, which `mlflow.start_run()` deletes from the environment. (Lessons from STaR, see `mini-star/SETUP.md`.)
- [verified] Accelerators offered: `GPU_1xA10`, `GPU_1xH100`, `GPU_8xH100`, `GPU_1xRTX6000`. A10 memory is 24 GB, about 22.1 GiB usable.
- [verified] CLI jobs can run up to 14 days.
- [verified] "There may be periods where capacity is constrained or unavailable in your region" (AI Runtime overview page).
- [verified] The `databricks_ai_v6` environment preinstalls torch 2.11, transformers 5.8.1 and peft 0.19.1 (used in STaR).
- [verified] The job command runs with errexit, so a save step needs `|| rc=$?` (STaR smoke v1).
- [design] One job is one recipe: training plus saving the checkpoint. The frozen evaluator runs as a separate job with its own code snapshot, taken from this repo at a pinned commit.

### 3.3 Storage and durability

| Data | V1 location | Why |
|---|---|---|
| Source code, recipes, notes | Git: this repo (environment) and the researcher's workspace repo, both pushed to private GitHub | Reconstructible from source control |
| Journal, lineage, evaluation results, per-item answers | `record/` (JSONL), committed and pushed by the controller after each change | [verified] We have no write access to a Unity Catalog schema except the shared production `<gateway-catalog>.default`, which we must not use. Delta tables and volumes wait for an operator-granted sandbox schema |
| Checkpoints (LoRA adapters) | Workspace folder `/Workspace/Users/<operator>/mini-athanor/<campaign>/ckpt/<id>/`, plus a copy in the record repo when under 50 MB | [verified] Written from serverless GPU in STaR. Rank-16 adapters on a 0.5B model are a few MB |
| Metrics | MLflow (automatic per job) + summary JSON in the record | MLflow is exportable; the record is the source of truth |
| Held-out suite | Operator directory, mode 0700, uploaded only for the final operator evaluation | Researcher and training jobs never see it |

**Retention note [verified 2026-12-29]:** the spec assumes the STaR implementation was deleted. It was not. The workspace run folders, the three MLflow experiments, the local repo and both GitHub copies all still exist. Durability rule for V1: nothing is only on the workspace. Everything needed to rebuild a result is in Git, plus the adapters copied into the record.

### 3.4 Researcher notifications [design, based on verified docs]

[verified] Options from the Claude Code docs (code.claude.com, 2026-12-29):
- the Monitor tool (a shell watch with a 30-minute maximum per watch, re-armable)
- background Bash
- `asyncRewake` hooks
- the cross-session messaging socket
- `claude -p --resume <id> "<msg>"` (starts a new turn in a stopped session)

The docs also say background tasks are not restored on resume.

V1 choice:
- The researcher arms a Monitor on `miniathanor events --follow`, a shell `tail -F` filter. Waiting costs no LLM tokens, and each job event wakes the session.
- If the session ends, a watchdog run by the operator restarts it in tmux with `claude --continue`.
- `miniathanor campaign resume` prints the full state from the record, so a fresh session needs nothing from the old context.

### 3.5 Evaluation integrity [design]

- **Frozen evaluator.**
  - The code lives in this repo under `src/miniathanor/evaluation/` and is pinned by commit hash in `configs/campaign.yaml` before the campaign.
  - The controller submits evaluation jobs from that commit only.
  - The researcher has no write access to this repo (OS permissions).
- **Development suite.**
  - Fixed before the campaign. Its content hash is recorded in the journal at `campaign init`.
  - The researcher sees aggregate scores and every scored answer, as in Athanor.
- **Held-out suite.**
  - Generated and stored by the operator (mode 0700).
  - The researcher is not told what is in it.
  - Scored once, after the campaign, by an operator command.
- **Decontamination.** This is Athanor's rule (Appendix A): lowercase, strip punctuation, and remove a training row when at least half of a benchmark item's 13-word sequences appear in it.
  - The controller scans every file in the job's code snapshot against the dev and held-out items before submitting.
  - The researcher sees only the count of matches.
  - Limit: data downloaded inside a job at run time is not scanned before the job. Each training job must write the exact training set it used to its output, and the controller scans it after the job and flags the checkpoint.

## 4. CLI (researcher-facing)

`miniathanor <noun> <verb>` with `--json` on every command. State-changing commands only write request files; the controller journals and acts on them. The verbs follow the spec (section 7). V1 implements this subset:

| Command | V1 | What it does |
|---|---|---|
| `campaign status` / `resume` | yes | Goal, budget used and left, queue, latest results, notes pointer |
| `job start --recipe r.yaml [--commit SHA]` | yes | Request a training job (recipe or a custom program in the workspace) |
| `job status/logs/wait/stop --id` | yes | Status from the journal; logs via the controller; stop as a request |
| `eval start --checkpoint ID` / `eval status` / `eval results --id` | yes | Dev-suite evaluation through the frozen evaluator; results include per-item answers |
| `data list/inspect/validate` | yes | Data pool listing; validate runs decontamination and returns counts only |
| `checkpoint list/inspect/lineage` | yes | Lineage DAG from the journal |
| `checkpoint submit --id` | yes | Marks the researcher's final choice (journaled) |
| `history`, `leaderboard`, `budget` | yes | Read-only views of the record |
| `notes` | yes | Path to the researcher's notes file (ordinary files in the workspace) |
| `events --follow` | yes | Stream of job and evaluation events for the Monitor tool |
| Operator: `campaign init/stop`, `eval heldout`, `controller run` | yes | Operator user only |

## 5. Budget enforcement [design]

The controller enforces the budget, not the researcher:

| Limit | How it is enforced |
|---|---|
| `max_concurrent_gpu_jobs` | A queue |
| `max_training_jobs` | Requests beyond it are rejected |
| `max_job_runtime_minutes` | Becomes `timeout_minutes`, and the controller also cancels past it |
| `max_gpu_hours` | Sum of AI Runtime `duration_seconds` for finished runs plus elapsed time for running ones; new jobs are rejected when the next job's maximum runtime would exceed it |
| `max_campaign_hours` | Wall clock from `campaign init` |

[verified] `duration_seconds` is elapsed job time from `started_at`, and it includes environment start-up (STaR validation). Billed GPU time is not visible to us, because we have no access to `system.billing`. The monetary budget stays off until pricing is verified.

[verified] Agent cost sources: Claude Code `/usage` (estimate at list price), `--output-format json` `total_cost_usd` in headless mode, and OpenTelemetry metrics `claude_code.token.usage` and `claude_code.cost.usage`. The transcript JSONL format "is internal to Claude Code and changes between versions" (docs), so V1 records `/usage` snapshots and transcripts, and parses them on a best-effort basis.

## 6. What we reuse from the STaR rebuild

| Piece | From | Use |
|---|---|---|
| Step verifier for column addition | `mini-star/src/mini_star/verify.py` | Reasoning-correctness metric on the synthetic arithmetic part of the dev suite |
| Bootstrap CI, exact McNemar | `mini-star/src/mini_star/evaluation.py` | Noise vs real gains |
| Response-only LoRA SFT loop, label masking tests | `mini-star/src/mini_star/training.py` | Starter trainer (adapted to a base model and GSM8K-style data) |
| AI Runtime YAML, persist, preflight patterns | `mini-star/infra/air/`, `scripts/` | Job templates |
| Split and decontamination discipline (unordered pairs) | `mini-star/src/mini_star/data.py` | Synthetic generator |
