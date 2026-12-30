# The Road to Recursive Self-Improvement: Building Mini-Athanor

*An experiment in letting an AI agent post-train a language model on its own, and in building the environment that makes its results trustworthy.*

Can an AI agent do post-training research by itself?

In 2026, [Athanor](https://arxiv.org/abs/2610.21055) showed that a team of four Claude agents could take a raw 4-billion-parameter base model and, with no human research advice, post-train it to the level of the vendor's own instruct release. I rebuilt a small version of that environment on Databricks ([code](https://github.com/bingq/mini-athanor)): one agent, one GPU, a 0.5-billion-parameter model, a math task and a 6-hour window.

The agent ran six training jobs, found a method that the default recipe missed, and raised accuracy on a sealed held-out suite from 23.9% (the base model) to 60.1%, against 46.2% for the default starter recipe. Its own inference cost about $3.2 to $3.5 at list price. The part that took most of the work was not the agent. It was the environment around it: the controller, the frozen evaluator, the budget and the record.

This experiment is a small window into a larger question about recursive self-improvement: when AI systems start doing AI research, what do we need to build so that we can believe their results?

## 1. From STaR to Athanor: where this fits on the road to RSI

Recursive self-improvement is the idea that a system makes itself better, and the better system is then better at improving itself. In my previous article I rebuilt [STaR](https://arxiv.org/abs/2203.14465) (2022, [my rebuild](https://github.com/bingq/mini-star)), an early, bounded form of this: a model writes its own reasoning, keeps what reaches the right answer, and trains on it again. The model produces its own training data, but a human still designs the loop and its rules.

[Athanor](https://arxiv.org/abs/2610.21055) (2026) moves one step further. The paper studies "a weaker form that can be measured today: frontier agents post-training a small raw base model with public data, as a test of their research potential." Here the agent designs the loop. It reads datasets and evaluation results, builds training data, writes and changes training code, tunes hyperparameters and decides what to try next.

This is still not recursive self-improvement in the strict sense. The agent improves a different, much smaller model, not itself. But it is the research step in the loop, done by an AI, and it can be measured.

## 2. What Athanor proposes, and why it matters

Athanor's authors report that earlier versions of their system, which prescribed a form for the research, required an approval for each experiment or used a central scheduler, constrained the stronger agents. So the final design does the opposite: full research autonomy for the agents, and an environment that takes care of everything else.

The results:

- **Instruct-level post-training by agents.** In a 104-hour campaign, four Claude Opus 5.5 agents, each with an eight-GPU node, improved [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) from 15.9 to 67.3 on a six-task development suite and from 9.2 to 48.2 on a held-out suite the agents never saw. The official [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) scores 66.5 and 47.9 under the same evaluator.
- **Cheap research, expensive compute.** The campaign cost about $11,800. The agents' own inference was $1,074, 9% of the total. Jobs held the GPUs for 93% of the available GPU hours.
- **A full record.** 500 jobs, 255 full evaluations and the lineage of every checkpoint, which let the authors study how the agents did research: they recombine known methods, progress as a team, converge early on one recipe, and inspect the form of their data but rarely its correctness.

Why this matters: if agents can run the research loop, the bottleneck moves from ideas to infrastructure. The question becomes what an environment must provide so that an agent's claimed improvement is real.

## 3. The core idea

Athanor separates three roles and makes the environment, not the agent, responsible for everything that must be trusted.

![Figure 1. The three roles in Mini-Athanor.](images/fig_architecture.png)

*Figure 1. The three roles. The researcher writes requests; the environment executes them and writes events and results back to the same record.*

The paper's design rests on three principles, and I kept all three:

1. **Separate research decisions from execution.** The agent decides what to train. The environment decides nothing about research. It runs requests, enforces the budget and measures results with an evaluator the agent cannot change.
2. **Externalize the research state.** Every request is written to an append-only journal before it runs. Every checkpoint records the recipe, code commit and parent checkpoints it came from. The agent keeps its own notes in its workspace. If the session dies, nothing important is lost.
3. **Keep the loop productive.** Jobs run asynchronously. The agent does not poll; finished jobs and evaluations are pushed into its session as events.

Together these give two loops that share one history (the paper's Algorithm 1). The researcher loop reads the record and writes requests. The environment loop executes requests and writes results back.

Two details matter more than they look.

**The held-out suite is sealed.** The agent sees a development suite and a leaderboard on it. A second suite, built from different questions, is kept by the operator and scored once, after the campaign. The agent does not know its contents and cannot request it. This is what separates "the agent improved the model" from "the agent fit the dev suite."

**The evaluator is frozen.** Prompt template, decoding settings, answer extraction and scoring are pinned to one commit before the campaign starts. A checkpoint is only ever compared under the same protocol.

## 4. How I built the environment on Databricks

My goal was a small, faithful rebuild of the environment, not a reproduction of the paper's result.

**Compute.** [Databricks AI Runtime](https://docs.databricks.com/aws/en/machine-learning/ai-runtime) (serverless GPU). Each job is a short YAML file: one A10 GPU, a managed environment with PyTorch and Hugging Face libraries, a code folder, a command, a timeout and no automatic retries. The controller submits it with the `databricks air` CLI and follows it to completion. No cluster to manage, nothing left running.

**Model and task.** [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), the base model, not the instruct one. The task is math with a final numeric answer. The 1,319 [GSM8K](https://huggingface.co/datasets/openai/gsm8k) test questions are split into 500 for the development suite and 819 for the held-out suite. Each suite also has 300 synthetic addition questions (2 to 7 digits) from different random seeds. Dev has 800 questions, held-out 1,119. The training pool the agent may use is GSM8K train plus synthetic addition with worked column traces.

**Frozen evaluator.** Prompt `Question: {q}\nAnswer:`, greedy decoding, up to 512 new tokens. The final answer is taken from `####`, then "the answer is", then the last number. Each item also records truncation, repetition loops and, for synthetic addition, whether every written step is correct (the step checker from [my STaR rebuild](https://github.com/bingq/mini-star)). Results come with bootstrap confidence intervals, and comparisons use an exact McNemar test on the same items. Running the same evaluation twice gave 800 of 800 identical responses.

**Decontamination.** Before and after every training job, the controller scans the job's training data for overlap with both suites: Athanor's 13-gram rule, plus a rule for repeated synthetic operand pairs. The scan after the job matters most, because much of the data is generated inside the job. In the campaign: 12 scans, and the 6 post-job scans covered 129,760 training rows, with 0 contaminated rows.

**The controller and the CLI.** The agent talks to the environment only through a small CLI. It never has Databricks credentials.

![Figure 2. The researcher's view of the leaderboard and of a checkpoint's lineage.](images/shot_cli.png)

*Figure 2. What the researcher sees: the dev leaderboard and the lineage of a checkpoint. The submission, ckpt-job-005, was trained from ckpt-job-004, which was trained from base.*

**The researcher.** [Claude Code](https://code.claude.com/docs/en/overview) (Opus 5.5) in a restricted session: a fixed tool list, a Bash sandbox, its own Git workspace and a short instruction file that describes the CLI, the budget and the goal, with no research advice. A watchdog restarts the session if it exits and pushes each finished job into it as a message.

**Budget.** A 6-hour campaign window, up to 10 training jobs, up to 6 GPU-hours, 60 minutes per job and 30 per evaluation. The controller checks the budget before starting each request and closes the campaign when the window ends.

![Figure 3. The event stream the environment pushed to the researcher during the campaign.](images/shot_events.png)

*Figure 3. The events pushed to the researcher during the 6-hour campaign: each job and evaluation as it was queued and finished.*

Five lessons from building it:

1. **Isolation is harder than it looks.** The plan was to run the researcher as a separate Linux user behind a proxy that only forwarded model calls. The proxy's first version let a path like `/ai-gateway/anthropic/../../api/2.0/clusters/list` through to the workspace API. A strict allowlist fixed that. Then the company's managed Claude Code configuration made a separate user impractical, so the researcher ran under my user inside Claude Code's restricted mode and Bash sandbox. Claude Code's [own documentation](https://code.claude.com/docs/en/sandboxing) says Bash sandboxing "isn't a security boundary." This was the weakest part of the rebuild, and I say so in the results.
2. **Test the evaluator with hostile inputs.** The first baseline evaluation crashed when a model wrote a 400-digit number, which became infinity and broke integer conversion. A fuzz test and a fix followed, and the evaluator was re-pinned before the real campaign.
3. **Work around platform limits early.** Workspace files are limited to 50 MB, and the base model is 988 MB. I split it into 48 MB chunks with a checksum that every job verifies when it rebuilds the file.
4. **Run a dry run with the real agent.** A 1-hour campaign with the real agent found six environment problems no unit test had: trust prompts that blocked the session, a contamination scan that rejected a job because the agent's notes quoted a dev question, failed jobs that left no logs, a platform retry that counted against the job limit, a budget check that reserved the worst case and held an evaluation for 18 minutes, and a controller that kept running after the window closed.
5. **Make the agent's waiting visible.** When the controller holds a request, it now posts the reason as an event. Without it, the agent could not tell a queue from a failure.

**Compute usage.** The campaign used 4.55 hours of job time on one A10 (training jobs and dev evaluations, as reported by the CLI, including start-up), 76% of the 6-hour window. Scoring the held-out suite took another 0.30 hours. The two baselines took 0.63 hours, the dry run 0.81 hours. The agent made 112 model calls. At Claude Opus 5.5 list prices that is about $3.2 to $3.5, about half of it for reading cached context.

## 5. Results

I compared three models on the same 1,119 held-out questions, scored once after the campaign:

- **A: the raw base model.**
- **B: the default starter recipe.** The starter code the agent received, run once as given: LoRA supervised fine-tuning on 5,000 GSM8K training examples, one epoch.
- **C: the agent's submission,** ckpt-job-005, chosen by the agent from its own checkpoints.

| Metric | A: raw base | B: default starter | C: agent |
|---|---:|---:|---:|
| Dev accuracy (800) | 0.260 (0.231-0.292) | 0.552 (0.515-0.586) | 0.676 (0.644-0.710) |
| Held-out accuracy (1,119) | 0.239 (0.214-0.265) | 0.462 (0.433-0.492) | 0.601 (0.572-0.629) |
| Held-out GSM8K (819) | 0.219 | 0.322 | 0.455 |
| Held-out synthetic (300) | 0.297 | 0.843 | 0.997 |
| Truncation rate (held-out) | 0.716 | 0.021 | 0.005 |
| Repetition rate (held-out) | 0.294 | 0.013 | 0.003 |

On the same held-out items, the agent's model was right where the starter was wrong 214 times, and the reverse 59 times (exact McNemar p = 8.1e-22). Against the base model the split was 450 to 46.

### Finding 1: the agent found a better method, not just better settings

![Figure 4. Dev accuracy of each checkpoint and the GPU timeline of the campaign.](images/fig_progress_timeline.png)

*Figure 4. Top: dev accuracy of every checkpoint the agent evaluated, against the base model and the default starter. Bottom: when each job and evaluation held the GPU.*

The agent's path, from the journal and its notes:

| Job | What the agent tried | Dev | GSM8K | Synthetic |
|---|---|---:|---:|---:|
| job-001 | Supervised fine-tuning on all of GSM8K train plus 2,000 addition traces, larger LoRA, 2 epochs | 0.583 | 0.348 | 0.973 |
| job-002 | Same, with calculator annotations stripped and all 5,000 addition traces | 0.598 | 0.358 | 0.997 |
| job-003 | Rejection-sampling fine-tuning from job-002 | 0.605 | 0.368 | 1.000 |
| job-004 | Few-shot self-distillation from the base model | 0.651 | 0.442 | 1.000 |
| job-005 | A STaR-style round from job-004 | **0.676** | 0.482 | 1.000 |
| job-006 | A third round | 0.670 | 0.472 | 1.000 |

The first three jobs are what most people would try: better supervised fine-tuning, then rejection sampling. They solved synthetic addition and then stalled on GSM8K at about 0.36. The agent then stopped tuning and wrote a diagnosis in its notes.

![Figure 5. The agent's own notes at the turning point of the campaign.](images/shot_notes.png)

*Figure 5. The agent's notes at the turning point. It suspected that imitating the terse GSM8K gold solutions was costing the model reasoning ability, and tested training on the model's own reasoning instead.*

Its hypothesis was that the 0.5B model loses reasoning ability by imitating the short gold solutions. It prompted the base model with four plain worked examples, sampled eight answers per training question with vLLM, kept up to four distinct correct ones per question (falling back to the gold solution where none was correct) and trained a fresh model on those. The same job measured that the base model, prompted this way, already answered 52.6% of GSM8K training questions correctly with greedy decoding. That is on training questions, not dev, but it is far above the 0.36 that imitation had reached on dev. Self-distillation added 7.4 GSM8K points on dev. A second round, sampled from the new model, added 4.0 more. A third round did not help (0.670), and the agent kept round two as its submission.

This is close to the paper's first finding: the agent recombined known methods (few-shot prompting, rejection sampling, STaR-style rounds) rather than inventing new ones. What it did well was notice that its first approach had stalled, form a hypothesis about why, and test it with one job.

### Finding 2: the gain is reasoning, not only format

The base model's 23.9% hides a format problem. It does not stop: 71.6% of its held-out answers run to the 512-token limit, and 29.4% fall into a repetition loop, often inventing a new question after the answer. Any training that teaches the model to stop will raise accuracy. So does the improvement go beyond format?

Three things say yes. The starter also fixes the format (truncation 2.1%) but stops at 32.2% on held-out GSM8K, against 45.5% for the agent. On the synthetic questions the step checker can verify, 99.7% of the agent's answers are right with every step correct. (A and B do not write the column format at all, so the checker cannot judge their steps.) And individual answers show the difference. One dev question:

```
The red rope was four times the length of the blue rope. The blue rope was
7 centimeters shorter than the yellow rope. If the 3 ropes had a combined
length of 37 centimeters, what was the length of the red rope?   (answer: 20)
```

The base model and the starter make the same slip, writing x + (x-7) + 4(x-7) = 37 as 6x - 21 = 37. The base model then concludes 8 and keeps generating a new, unrelated question until it hits the token limit. The starter stops cleanly but answers 10.68. The agent's model writes:

```
... the length of the red rope is 4 * (Y - 7) = 4Y - 28. The total length
of the three ropes is 37 centimeters, so we can write the equation:
Y + (Y - 7) + (4Y - 28) = 37. Combining like terms, we get 6Y - 35 = 37.
... Y = 12. Therefore, the length of the red rope is 4Y - 28 = 48 - 28 = 20
centimeters. The answer is 20.
#### 20
```

![Figure 6. Held-out accuracy of the three models.](images/fig_heldout.png)

*Figure 6. Held-out accuracy by source, with 95% confidence intervals. The held-out suite was scored once, after the campaign.*

### Finding 3: the environment carried the load

The 6-hour campaign ran with 0 controller errors and 0 platform failures. Every request was journaled before it ran, every checkpoint has a lineage, and the GPU was busy 76% of the window. That was not true of the first attempt. The dry run's six problems were all in the environment, and each one cost the agent time or blocked it. The agent's own research was the cheapest part: about $3.2 to $3.5 of inference against 4.55 GPU-hours.

This matches the paper's argument. Athanor's authors report that the agents' inference was 9% of their campaign's cost, and that the agents spent most of their time waiting on jobs. The difficult engineering is in the environment: making execution reliable, measurement fixed and the record complete, so the agent can spend its effort on research.

### What this does and does not show

The experiment shows that the Athanor environment design can be rebuilt on Databricks AI Runtime at small scale, and that a single Claude agent, given no research advice, improved a 0.5B base model well beyond the default recipe on a sealed held-out suite.

It has clear limits:

- **Compute is not matched.** The starter is one 1-epoch job. The agent used six training jobs and seven evaluations. A fair test of the agent's research is a baseline that spends the same GPU-hours, for example a hyperparameter search over the starter recipe.
- **One campaign, one seed.** The confidence intervals cover variation across questions, not across campaigns or training seeds.
- **Selection on dev.** The agent picked the best of its six checkpoints by dev score. The held-out suite corrects for that, and the drop from dev to held-out (0.676 to 0.601) is mostly the different mix of questions: held-out is 73% GSM8K, dev 62.5%. Per source, the agent's GSM8K score goes from 0.482 on dev to 0.455 on held-out.
- **Isolation was weaker than planned.** The agent ran under my user in a sandbox that its own documentation does not call a security boundary. None of its tool calls touched the held-out files, and a check before the campaign, on a test campaign with the same sandbox rules, showed that the agent's shell commands could not read the held-out file. Still, this is weaker than a separate user with no access at all.
- **Small scale.** One agent, one GPU, one task, six hours, against the paper's four agents, 32 GPUs, six tasks and 104 hours.

## 6. What comes next on the road to RSI?

The next experiment is the compute-matched baseline: give a plain hyperparameter search the same 4.55 GPU-hours and see how much of the gap remains. After that, repeat the campaign several times to see how much the agent's path and result vary, and test whether the environment recovers when the researcher session is killed mid-campaign, which this run never needed.

STaR showed that a model can generate the training signal for its successor. Athanor shows that an agent can run the research that designs such loops. In both, the outcome depends on what the loop is measured against. In STaR, the risk was a verifier that checked only the answer. Here, it is an evaluator, a held-out suite and a record that the agent must not be able to change. As AI systems take over more of their own research, the environment that measures them becomes the part we most need to get right.

When the agent does the research, make the environment the part you can trust.

---

*Code, the environment, the campaign record and the charts for this rebuild: [github.com/bingq/mini-athanor](https://github.com/bingq/mini-athanor). Paper: Zhou, Wang, Fan, Shu, Liu, Zhang, Ling, Wei. "Athanor: An Agent-Native System for Autonomous Post-Training Research." [arXiv:2610.21055](https://arxiv.org/abs/2610.21055). STaR: Zelikman, Wu, Mu, Goodman. "STaR: Self-Taught Reasoner. Bootstrapping Reasoning With Reasoning." NeurIPS 2022, [arXiv:2203.14465](https://arxiv.org/abs/2203.14465). Previous article: "The Road to Recursive Self-Improvement: Rebuilding STaR" ([github.com/bingq/mini-star](https://github.com/bingq/mini-star)).*
