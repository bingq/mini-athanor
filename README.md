# mini-athanor

A small rebuild of the environment from **Athanor: An Agent-Native System for Autonomous Post-Training Research** (Zhou et al., 2026, arXiv:2610.21055) on Databricks AI Runtime. One Claude Code agent post-trains `Qwen2.5-0.5B` (base) on math, on one A10 GPU, with no research advice. The environment around it provides a controller, a frozen evaluator, a sealed held-out suite, a budget and a persistent record. This is not a reproduction of the paper's 4-agent, 104-hour campaign.

- Article: [docs/article/mini_athanor_article.md](docs/article/mini_athanor_article.md) ([PDF](docs/article/mini_athanor_article.pdf))
- Design: [docs/architecture.md](docs/architecture.md), [docs/research_design.md](docs/research_design.md), recovery: [docs/recovery.md](docs/recovery.md)
- Original brief: [PROJECT_SPEC.md](PROJECT_SPEC.md)

## Results (campaign run-001, 2026-12-29, 6-hour window)

Sealed held-out suite (819 GSM8K test questions + 300 synthetic addition questions), scored once after the campaign. Full report: [docs/campaign_report_run-001.md](docs/campaign_report_run-001.md).

| Model | Held-out (1,119) | GSM8K (819) | Synthetic (300) |
|---|---:|---:|---:|
| A: raw base | 0.239 (0.214-0.265) | 0.219 | 0.297 |
| B: default starter recipe | 0.462 (0.433-0.492) | 0.322 | 0.843 |
| C: agent submission (ckpt-job-005) | 0.601 (0.572-0.629) | 0.455 | 0.997 |

C vs B on the same items: 214 vs 59 discordant, exact McNemar p = 8.1e-22.

![Dev accuracy per checkpoint and GPU timeline](docs/article/images/fig_progress_timeline.png)

What the agent did: supervised fine-tuning (twice), rejection-sampling fine-tuning, then few-shot self-distillation from the base model and two STaR-style rounds. Its notes record the turning point: imitating the terse GSM8K gold solutions capped the 0.5B model at about 0.36 on GSM8K, while training on the model's own correct reasoning raised it to 0.482 on dev.

Limits: compute is not matched (B is one 1-epoch job; the agent used 4.55 hours of job time), one campaign and one seed, the submission was picked on dev among 7 checkpoints, and the researcher ran in a sandbox under the operator's user rather than as a separate user.

Cost: 4.55 hours of A10 job time in the campaign; agent inference about $3.2-3.5 at Claude Opus 5.5 list price.

## Layout

| Path | What |
|---|---|
| `src/miniathanor/` | Record (journal, replay, lineage), budget, controller, executors (local, AI Runtime), CLI, suites and decontamination, frozen evaluator |
| `starter/` | Starter training code and the researcher's instruction file (`RESEARCHER.md`) |
| `jobs/eval_entry.py` | Evaluation job entry point |
| `recipes/` | Default starter recipe (baseline B) |
| `infra/` | Researcher session, sandbox and isolation checks, watchdog, campaign setup, report, chart and screenshot scripts |
| `tests/` | CPU tests (protocol and fuzz, data and record, budget, end-to-end local campaign, model cache, held-out) |
| `record/run-001/` | The campaign record: journal, events, dev and held-out results, checkpoint metadata, and the researcher's notes, recipes and scripts |
| `docs/` | Design, baselines, dry run, campaign report, article |

## Run

```bash
python -m venv .venv && .venv/bin/pip install -e . pytest ruff
.venv/bin/pytest -q
```

A campaign on Databricks needs a workspace with AI Runtime, a Databricks CLI profile and Claude Code. Steps: [docs/recovery.md](docs/recovery.md) and `infra/setup_campaign.sh`.
