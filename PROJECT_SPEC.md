# Project: Mini-Athanor on Databricks

Operator's specification, captured verbatim on 2026-12-29 (sections 1-20), followed by the operator's notes. Implementation status and deviations live in `docs/` and `TASKS.md`, not here.

## 1. Research Background

I am studying Recursive Self-Improvement (RSI) through reading research papers, implementing algorithms, running experiments, and writing technical articles.

My previous research project was rebuilding STaR (Bootstrapping Reasoning With Reasoning) using:

- Qwen2.5-0.5B-Instruct
- LoRA
- PyTorch and Hugging Face Transformers
- Databricks AI Runtime
- Serverless GPU compute
- MLflow
- A deterministic step-level reasoning verifier

I published a technical article titled: The Road to Recursive Self-Improvement: Rebuilding STaR

Unfortunately, the previous implementation was deleted due to a retention policy. Assume no existing implementation is available.

I have now finished reading the following paper: Athanor: An Agent-Native System for Autonomous Post-Training Research, https://arxiv.org/abs/2610.21055

Read the paper before designing the system. Pay particular attention to Sections 2, 3, 4, 5, 6 and Appendix A.

Verify whether the official repository is available. Do not assume its availability.

My next research project is: The Road to Recursive Self-Improvement: Building Mini-Athanor on Databricks

## 2. Research Objective

Build a small-scale autonomous post-training research environment inspired by Athanor.

The primary research question is: Can a frontier AI agent autonomously discover effective post-training recipes that improve a small base model within a fixed computational budget?

The system should enable Claude Code to act as a researcher that independently:

1. Inspects training data and model behavior.
2. Identifies weaknesses in the current model.
3. Develops research hypotheses.
4. Designs training recipes.
5. Writes and modifies training programs.
6. Submits GPU experiments.
7. Evaluates resulting checkpoints.
8. Analyzes experimental evidence.
9. Decides what to try next.
10. Records research findings.
11. Selects the best candidate checkpoint.

The long-term objective is to build reusable infrastructure for future RSI research projects.

## 3. Target Scope — Version 1

| Component | Configuration |
|---|---|
| Researcher agent | Claude Code |
| Researcher count | 1 |
| Base model | Qwen2.5-0.5B (raw base model) |
| Platform | Databricks |
| Compute | Databricks AI Runtime / Serverless GPU |
| GPU count | 1 |
| Training framework | PyTorch, Transformers, PEFT |
| Initial training method | LoRA + SFT |
| Primary capability | Mathematical reasoning |
| Initial dataset size | Approximately 5,000–10,000 examples |
| Experiment tracking | MLflow |
| Persistent storage | Unity Catalog Volumes / Delta Tables |
| Source control | Git |
| Initial campaign budget | 6 hours |
| Maximum experiments | 10 initially |
| Teacher models | Prohibited during the campaign |

These are initial design targets. Validate feasibility against the actual environment before implementation. The six-hour budget is a proposed experimental constraint, not a guaranteed runtime.

## 4. Core Design Principles

Preserve the three central design principles of Athanor.

### 4.1 Separate research decisions from execution

The researcher agent owns all research decisions. The environment owns: resource allocation; job submission and execution; checkpoint management; evaluation; experiment tracking; failure recovery; budget enforcement. Avoid hardcoding research strategies into the environment. The researcher should be free to develop its own hypotheses, training code, data mixtures and experimental strategies.

### 4.2 Externalize the research state

All important research state must exist outside the agent's context window and session. Persist: research goals; experimental recipes; training code versions; dataset versions; hyperparameters; job requests; job status changes; training metrics; checkpoint lineage; evaluation results; individual model answers; research notes; agent actions and available transcripts; failures and recovery attempts; compute consumption. A new Claude Code session should be able to resume the campaign using the persistent research record.

### 4.3 Keep the research loop productive

Support asynchronous experiment execution. The researcher should be able to: submit experiments without blocking; inspect previous experimental results; prepare subsequent experiments; receive or retrieve job completion events; resume research after a session interruption. Training jobs must survive the termination of the Claude Code session. For Version 1, use a single GPU and queue experiments when necessary.

## 5. System Architecture

Implement three separate roles.

- **Researcher.** Claude Code running locally on my Mac. Responsibilities: research decisions; code development; experimental design; result analysis; research notes; checkpoint selection.
- **Environment.** Databricks-based execution infrastructure. Responsibilities: run training programs; execute evaluation; manage datasets; store checkpoints; track experiments; maintain research history; enforce resource limits.
- **Operator.** A human operator, initially myself. Responsibilities: define the campaign objective; configure the research budget; establish evaluation protocols; manage infrastructure permissions; start and stop campaigns; execute final held-out evaluation. The operator should provide no research advice during an autonomous campaign.

## 6. Databricks Architecture Mapping

| Athanor Component | Mini-Athanor Implementation |
|---|---|
| Researcher Agent | Claude Code |
| Research workspace | Local Git repository |
| Managed jobs | Databricks Jobs |
| GPU execution | Databricks AI Runtime |
| Athanor CLI | Custom Python CLI |
| Research journal | Delta Tables |
| Experiment tracking | MLflow |
| Checkpoint lineage | Delta Tables + MLflow tags |
| Artifact store | Unity Catalog Volumes |
| Data pool | Versioned datasets |
| Frozen evaluator | Protected evaluation job |
| Held-out suite | Separate restricted storage |
| Operator | Human-controlled CLI or notebook |

Verify current Databricks capabilities using official documentation. Do not invent SDK methods, configuration parameters, GPU availability or pricing.

## 7. Command-Line Interface

Build a simple agent-friendly CLI inspired by Athanor. Proposed command name: `miniathanor`.

```
Campaign management
miniathanor campaign init
miniathanor campaign status
miniathanor campaign resume
miniathanor campaign stop

Training jobs
miniathanor job start --recipe recipe.yaml
miniathanor job status --id JOB_ID
miniathanor job logs --id JOB_ID
miniathanor job wait --id JOB_ID
miniathanor job stop --id JOB_ID

Evaluation
miniathanor eval start --checkpoint CHECKPOINT_ID
miniathanor eval status --id EVAL_ID
miniathanor eval results --id EVAL_ID

Data management
miniathanor data list
miniathanor data inspect --id DATASET_ID
miniathanor data validate --id DATASET_ID

Checkpoint management
miniathanor checkpoint list
miniathanor checkpoint inspect --id CHECKPOINT_ID
miniathanor checkpoint lineage --id CHECKPOINT_ID
miniathanor checkpoint submit --id CHECKPOINT_ID

Research history
miniathanor history
miniathanor leaderboard
miniathanor notes
miniathanor budget
```

The exact interface can be refined during implementation. Every command should support structured JSON output for programmatic use. Every state-changing command must leave a persistent research record.

## 8. Training Framework

Provide a minimal, working starter implementation for: loading Qwen2.5-0.5B-Base; loading training datasets; tokenization; LoRA configuration; supervised fine-tuning; checkpoint saving and loading; training metrics; evaluation; MLflow tracking. The agent should be allowed to modify or replace training code.

An example recipe could look like:

```yaml
experiment:
  name: sft_baseline_001
  parent_checkpoint: base

model:
  name: Qwen/Qwen2.5-0.5B

training:
  method: sft
  epochs: 1
  learning_rate: 0.0002
  batch_size: 4
  gradient_accumulation_steps: 4
  max_seq_length: 1024

lora:
  rank: 16
  alpha: 32
  dropout: 0.05

data:
  dataset: math_train_v1
  max_samples: 5000

evaluation:
  suite: math_development_v1
```

These values are examples, not predetermined research decisions. The environment should also support agent-written training programs beyond declarative YAML recipes.

## 9. Evaluation Design

Evaluation integrity is a critical requirement. Implement three separate datasets or evaluation mechanisms.

- **Training dataset.** Accessible to the researcher. Public datasets or locally generated problems. Subject to decontamination checks.
- **Development suite.** Fixed before the campaign. Used for experimental feedback and checkpoint selection. Returns aggregate scores and individual scored answers. Cannot be modified by the researcher.
- **Held-out suite.** Completely inaccessible to the researcher. Evaluated only after the campaign ends. Measures similar mathematical capabilities using different problems. Controlled by the operator.

Evaluate suitable public mathematical reasoning datasets, such as GSM8K, alongside deterministic synthetic arithmetic problems. Verify licensing, dataset splits, contamination risks and suitability before choosing them.

## 10. Frozen Evaluator

Implement an evaluator that the researcher cannot modify during a campaign. Where technically possible, enforce separation through Databricks identities, permissions and separate execution environments rather than relying on instructions alone. The training execution identity must also have no access to held-out data. Use a fixed inference and scoring protocol.

Record: exact-match accuracy; final-answer correctness; generated response; reference answer; token length; truncation; repetition loops; invalid output format; evaluation seed; decoding parameters.

Where feasible, implement a deterministic step-level verifier for arithmetic reasoning. This is particularly important because my previous STaR research distinguished between final-answer correctness and written reasoning correctness. A model can produce a correct final answer through incorrect reasoning. Do not claim that a deterministic verifier can check arbitrary natural-language reasoning. Clearly define its supported reasoning format.

## 11. Research Record and Checkpoint Lineage

Maintain a persistent record linking every evaluation result to the exact experiment that produced it. Suggested logical entities: campaigns, experiments, recipes, datasets, jobs, job_events, checkpoints, checkpoint_parents, evaluations, evaluation_items, research_notes, agent_sessions, resource_usage.

Support checkpoint lineage as a directed acyclic graph (DAG). A checkpoint may have one parent through continued training, or multiple parents through weight merging. Record sufficient metadata to reconstruct the training procedure. For LoRA checkpoints, preserve the base-model revision, adapter configuration and adapter ancestry.

## 12. Autonomous Research Loop

Implement the following conceptual architecture inspired by Algorithm 1 of Athanor.

```
history = persistent_record()

# Researcher loop
while research_open():
    evidence = inspect(history)
    action = researcher.develop(evidence)
    submit(action)

# Environment loop
while execution_open():
    updates = collect_job_updates()
    history.record(updates)

    for job in ready_work(history):
        launch_async(job)
```

These loops should operate independently. The actual implementation should use Claude Code's supported capabilities. Investigate whether completion notifications, callbacks, hooks or an external controller are most appropriate. Avoid unnecessary continuous LLM polling while GPU jobs are running.

## 13. Initial Research Campaign

The first campaign should provide the researcher with a simple objective: Maximize mathematical reasoning performance of Qwen2.5-0.5B-Base on the development suite within the allocated research budget.

Do not prescribe a specific training strategy beyond providing starter code. The researcher should be able to explore: training data selection; data filtering; data mixtures; learning rates; LoRA configurations; rationalization; rejection-sampling fine-tuning; self-distillation; training stage ordering; alternative training programs; error analysis. Do not require the researcher to try every method. The research strategy should emerge from experimental evidence.

## 14. Baselines and Experimental Controls

Before running the autonomous campaign, establish:

- **Baseline A — Raw Base Model.** Evaluate the original untrained-for-this-task base model.
- **Baseline B — Default Starter.** Run the provided SFT starter code unchanged.
- **Experiment C — Autonomous Research.** Allow Claude Code to independently improve the training recipe within the research budget.

Compare:

| Metric | Base | Default Starter | Agent |
|---|---|---|---|
| Development accuracy | | | |
| Held-out accuracy | | | |
| Reasoning correctness | | | |
| Truncation rate | | | |
| Repetition rate | | | |
| GPU hours | | | |
| Agent inference cost | | | |
| Total cost | | | |

Use repeated evaluation seeds where appropriate. Distinguish actual performance improvements from evaluation noise. Clearly document differences in compute budgets between baselines and the autonomous campaign. Plan a compute-matched baseline for a more rigorous follow-up experiment.

## 15. Resource and Cost Controls

Implement externally enforced limits. Initial targets:

```yaml
budget:
  max_campaign_hours: 6
  max_training_jobs: 10
  max_concurrent_gpu_jobs: 1
  max_job_runtime_minutes: 60
  max_gpu_hours: 6
```

Make these configurable. Also support a monetary budget once actual Databricks pricing and inference pricing are verified.

Track: GPU allocation time; GPU utilization when available; training time; evaluation time; job startup time; failed job costs; agent input and output tokens; cached tokens when available; agent inference cost; total estimated research cost.

Do not launch an expensive campaign during infrastructure development. Start with CPU tests, then a minimal GPU smoke test. Require explicit operator approval before launching the full paid campaign.

## 16. Persistence and Reproducibility

My previous project was lost because of a retention policy. Prevent this from happening again. Design the project so that the entire infrastructure can be reconstructed from source-controlled code.

Requirements: Git-versioned source code; versioned environment definitions; pinned dependencies; versioned training recipes; reproducible dataset preparation; exportable MLflow metrics; exportable research journals; persistent checkpoint storage; campaign recovery after interruption; documented backup and restoration procedures.

Do not rely exclusively on ephemeral GPU storage, notebook sessions or workspace-local files. Respect organizational retention and data governance policies. Do not export company-owned data or credentials to unauthorized locations.

## 17. Proposed Repository Structure

```
mini-athanor/
├── README.md
├── CLAUDE.md
├── pyproject.toml
├── configs/
│   ├── campaign.yaml
│   ├── training.yaml
│   └── evaluation.yaml
├── src/
│   └── miniathanor/
│       ├── cli/
│       ├── environment/
│       ├── training/
│       ├── evaluation/
│       ├── datasets/
│       ├── checkpoints/
│       ├── research/
│       ├── tracking/
│       └── budget/
├── recipes/
├── jobs/
├── notebooks/
├── tests/
├── docs/
│   ├── architecture.md
│   ├── research_design.md
│   ├── evaluation_protocol.md
│   └── recovery.md
└── infrastructure/
```

Adapt this structure if there is a simpler or more maintainable design.

## 18. Future Extensions

Design for future extensibility, but do not implement all of these in Version 1: GRPO; mixed greedy and sampled rollouts; multi-agent research; checkpoint sharing; weight merging; task vector extrapolation; multiple model families; heterogeneous researcher agents; automated benchmark generation; synthetic data flywheel; research trajectory analysis; training future researcher models on research trajectories; automated improvement of the research environment itself.

## 19. Success Criteria

Version 1 is successful when:

1. Claude Code can submit a training experiment to Databricks.
2. Training executes independently on GPU infrastructure.
3. A checkpoint is durably saved.
4. A protected evaluator scores the checkpoint.
5. Claude Code receives or retrieves the results.
6. Claude Code analyzes individual model answers.
7. Claude Code independently proposes and executes another experiment.
8. Every result can be traced back to its recipe, data and parent checkpoint.
9. The campaign can recover from a terminated agent session.
10. The operator can independently evaluate the selected checkpoint on a sealed held-out suite.

A performance improvement is desirable but is not required to demonstrate that the infrastructure works.

## 20. How I Want You to Proceed

Act as my principal AI research engineer and technical collaborator.

First:

1. Read and understand the Athanor paper.
2. Inspect the available local development environment.
3. Verify current Databricks AI Runtime capabilities and limitations.
4. Identify any available existing implementation that we can reuse.
5. Propose the simplest technically sound architecture.
6. Identify engineering risks, dependencies and expected costs.
7. Produce a phased implementation plan.
8. Write the architecture and research design documents.
9. Begin implementing the smallest end-to-end working system.

Prioritize a working vertical slice over a large framework. Do not overengineer. Do not invent technical capabilities or APIs. Distinguish verified facts from design assumptions. Use English for source code, documentation and code comments. Explain technical decisions to me in Chinese unless I request otherwise. The researcher must remain free to make research decisions, while the environment enforces execution, evaluation integrity and resource constraints.

## Operator notes (appended to the spec)

Translated from Chinese:

1. Save the above as `PROJECT_SPEC.md` in the project root, then start Claude Code in `mini-athanor/` and give it: "Read PROJECT_SPEC.md and start implementing this project. Begin with architecture validation and a minimal end-to-end working prototype. Create a CLAUDE.md file to maintain project context across sessions. Track implementation progress in TASKS.md so that future sessions can resume without losing context."
2. Separate Claude Code's two roles:
   - **Infrastructure Engineer:** builds the Mini-Athanor system.
   - **Researcher Agent:** does autonomous research inside the Mini-Athanor environment.

   Use separate Claude Code sessions, working directories and permission boundaries. Otherwise the researcher agent can also modify the evaluator, the infrastructure and the experiment rules, which weakens the credibility of the experiment. Keep this design principle from day one.
