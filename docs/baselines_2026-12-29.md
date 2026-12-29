# Baselines A and B (campaign baseline-001, 2026-12-29)

- Evaluator commit 5ca380a (re-pinned after eval-001 crashed; see the journal entry `evaluator_repinned`).
- Dev suite: 800 items (500 GSM8K test + 300 synthetic addition, 2-7 digits). Greedy, 512 new tokens, stop at `\n\nQuestion:`.
- Base model: Qwen/Qwen2.5-0.5B @ 060db649. B is the starter recipe unchanged (`recipes/starter_sft.yaml`): 1 epoch on 5,000 GSM8K train rows, LoRA r16 on q/k/v/o, lr 2e-4, eff. batch 16, 313 steps.
- Table printed from `record/results/eval-003` and `eval-004` by a script (not typed).

| Metric | A: raw base (eval-003) | B: starter SFT (eval-004) |
|---|---:|---:|
| Dev accuracy (800) | 0.260 (0.231-0.292) | 0.552 (0.515-0.586) |
| GSM8K accuracy (n=500) | 0.216 | 0.378 |
| Synthetic accuracy (n=300) | 0.333 | 0.843 |
| Truncation rate | 0.677 | 0.011 |
| Repetition-loop rate | 0.311 | 0.007 |
| Invalid-format rate | 0.000 | 0.000 |
| Mean new tokens | 382 | 94 |
| Right answer + correct steps (synthetic) | 0.000 | 0.000 |
| Step verdicts (synthetic) | unsupported_format 300 | unsupported_format 300 |

- Paired exact McNemar, B vs A, same 800 items: B-only correct 277, A-only correct 43, p = 5.0e-43.
- Determinism: eval-004 and eval-002 (the same checkpoint, scored by evaluator a33706e vs 5ca380a) gave identical responses on 800/800 items. Accuracy is the same, 0.5525.
- Job run time: job-001 222 s (training); eval-002 362 s; eval-003 395 s; eval-004 342 s; eval-001 393 s (failed, the crash). Total 0.476 GPU-hours of the 1.5 approved.
- The step verifier applies to 0 items in both baselines: neither model writes the column format. Reasoning correctness can only be measured once a model uses the supported format.
