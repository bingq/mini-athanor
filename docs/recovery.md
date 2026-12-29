# Operator runbook: start, recover, back up

## Start a campaign (operator user)
1. Commit the environment repo; `campaign init` pins its HEAD as the frozen evaluator.
2. `miniathanor campaign init --dir <C> --name <n> --workspace <W> --executor air --profile <P> --persist-root /Workspace/Users/<op>/mini-athanor/<n>`
3. Upload the data pool to the path jobs read (`data_pool_remote`), then `cd <C>/record && git init` and add a private remote.
4. `miniathanor --campaign <C> campaign start`, then start the controller detached:
   `setsid nohup miniathanor --campaign <C> controller run --interval 60 > <C>/controller.log 2>&1 &`
5. Start the researcher session as the researcher user (see TASKS.md P3).

## Recover
- Controller died: start it again (same command). It rebuilds all state from `record/journal.jsonl`;
  submissions use the job id as idempotency key, so a job is never started twice.
- Researcher session died: restart Claude Code in the workspace (`claude --continue`); the first
  command is `miniathanor campaign resume`. Background monitors are not restored by Claude Code
  (documented), so re-arm `miniathanor events --follow`.
- Machine lost: clone the environment repo, the record repo and the researcher workspace from
  GitHub; checkpoints are in `record/checkpoints/` (Git) and on the workspace path in the journal.

## Back up
- The controller commits and pushes `record/` after every change.
- The researcher workspace is a git repo; the operator pushes it to a private remote.
- MLflow runs are per job (AI Runtime); the record keeps the metrics needed to rebuild tables.

## Held-out evaluation (operator, after `campaign stop`)
Submit one evaluation per checkpoint with the held-out suite instead of the dev suite (same frozen
evaluator commit), by an operator-only command added in P7. Researchers are never told what the
held-out suite contains.
