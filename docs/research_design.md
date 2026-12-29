# Mini-Athanor research design and evaluation protocol (Version 1)

Status: proposal, 2026-12-29. Items marked **[operator]** must be fixed by the operator before the campaign starts. Once fixed, the researcher cannot change them.

## 1. Question

Can one Claude Code researcher, given starter code and no research advice, improve Qwen2.5-0.5B (raw base, `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987`, Apache-2.0, not gated: [verified] HF API 2026-12-29) on mathematical reasoning within a fixed GPU budget? How far does it get beyond the default starter recipe?

This is a scaled-down version of Athanor's AutoPostTrain setting (paper Section 2.1):

| | Athanor | Mini-Athanor |
|---|---|---|
| Researchers | 4 | 1 |
| Capabilities | 6 | 1 (math) |
| GPUs | 8 per agent | 1 A10 |
| Campaign | 104 hours | 6 GPU-hours |

## 2. Data

| Pool | Source | License [verified HF API] | Use |
|---|---|---|---|
| GSM8K train | `openai/gsm8k` main, train (7,473) | MIT | Researcher training pool |
| GSM8K test | `openai/gsm8k` main, test (1,319) | MIT | Split into dev (500) and held-out (819) by a seeded shuffle |
| Synthetic arithmetic | Our generator (from `mini-star/data.py`) | Ours | Training pool (seed T), dev (seed D), held-out (seed H, kept by the operator) |
| Optional public math data | e.g. `EleutherAI/hendrycks_math` (MIT), `meta-math/MetaMathQA` (MIT), `TIGER-Lab/MathInstruct` (MIT), `nvidia/OpenMathInstruct-2` (CC-BY-4.0) | as listed | **[operator]** See the teacher-model question below |

**Teacher-model question (decided 2026-12-29: option a, as in Athanor):** MetaMathQA, MathInstruct and OpenMathInstruct-2 were made with other models' outputs. The spec forbids teacher models during the campaign. Athanor forbade calling or downloading other models, but allowed public datasets, including a distilled one (its reference [1], AM-Thinking-v1-Distilled). Choose one:
- (a) Like Athanor: any public dataset is allowed, after decontamination.
- (b) Stricter: only human-written or generated-by-us data (GSM8K train, MATH train, synthetic).

**Contamination checks [design]:**
- **Every training dataset**, registered or written by a job, is checked against dev and held-out items with Athanor's 13-gram rule (Appendix A).
- **GSM8K test is public** and the researcher has web access, so the record also flags any training row matching a held-out item. The held-out score is then reported with and without flagged checkpoints.

## 3. Evaluation protocol (frozen evaluator) [operator, proposed values]

| Setting | Proposed value |
|---|---|
| Prompt | Zero-shot, fixed template `Question: {question}\nAnswer:` |
| Decoding | Greedy (`do_sample=False`), max 512 new tokens, stop at `\n\nQuestion:` |
| Answer extraction | In order: `#### N`, then `The answer is N`, then the last number in the response. The method used is recorded per item |
| Scoring | Final-answer correctness (numeric equality after removing commas). Exact-match on the normalized string is reported too |
| Per-item record | question id, generated response, reference, extracted answer, extraction method, correct, token length, truncated (hit the limit), repetition loop (a 20-token window repeated 3 or more times), invalid format (no number found) |
| Step verifier | Synthetic arithmetic items only. Checks the column-addition format defined in `mini-star/verify.py` (`Column i: x + y + carry c = s, write w, carry k.`). Reports `faithful`, `wrong_digit`, `carry_error`, `arith_error`, `assembly_error` or `unsupported_format`. It does **not** check free-form natural-language reasoning; responses in other formats count as `unsupported_format`, not as wrong |
| Noise | Greedy decoding is deterministic, so "seeds" do not apply. Uncertainty is a bootstrap 95% CI over items; two checkpoints are compared with an exact McNemar test on the same items. For the final candidates, also 3 sampled runs (temperature 0.6, seeds 1-3) |
| Selection rule | The researcher submits one checkpoint (`checkpoint submit`). If none is submitted, the highest dev score wins. The held-out suite is scored once, after the campaign, on the submission and on Baselines A and B |

## 4. Baselines and controls

| ID | What | Compute |
|---|---|---|
| A | Raw base model, frozen evaluator | One dev evaluation and one held-out evaluation |
| B | Starter SFT recipe unchanged (GSM8K train, 1 epoch, LoRA r16) | One training job plus evaluations |
| C | Autonomous campaign | At most 6 GPU-hours, at most 10 training jobs |
| D (follow-up) | Compute-matched non-agent baseline, e.g. a random search over the starter recipe's hyperparameters for the same GPU-hours | Same as C |

The report states each arm's GPU-hours, the agent's tokens and estimated cost, and the difference in compute between B and C.

## 5. Cost (estimates, labeled)

- **GPU:**
  - [verified] Price per A10-hour is not visible to us (no `system.billing` access, as in STaR).
  - Measured job times from STaR on an A10:
    - 0.5B model, about 1,000 generations of about 150 tokens: under 3 minutes
    - start-up: about 1-1.5 minutes per job
    - 58 LoRA steps: under 2 minutes
  - [estimate] One GSM8K training epoch (7.5k rows, about 300 tokens) plus a dev evaluation of 800 items is about 15-25 minutes per experiment. That fits 10 experiments in 6 GPU-hours.
- **Agent:** [estimate, derived] Athanor reports $1,074 for 4 agents over 104 hours, about $2.6 per agent-hour. One agent for a 6-hour campaign is roughly $15-30 at list prices. To be measured with `/usage` and OpenTelemetry.

## 6. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Researcher isolation is only as strong as OS users | Weak integrity claims | Separate Linux user, no Databricks credentials, a 0700 held-out directory. The limits are written down in the article |
| Jobs download data at run time | Contamination not caught before the job | Jobs must save the data they trained on; the controller scans it after the job |
| A10 capacity unavailable | Campaign stalls | Queue waits; the outage is added to the campaign window (as Athanor did) |
| Raw base model rambles (no EOS) | Truncation, repetition | Recorded per item; the stop sequence is part of the frozen protocol |
| Unity Catalog not writable | No Delta tables | JSONL record in Git; Delta export once a sandbox schema is granted |
| Session dies mid-campaign | Lost context | Record-first design; `campaign resume`; watchdog restart |
| Spending without approval | Cost | The controller refuses `job start` until the operator runs `campaign start` |
