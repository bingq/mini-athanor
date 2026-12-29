# Research notes

## Context (15:48)
- Budget: 6 GPU-h, 6 wall-h, 10 training jobs, 60 min max per job, 30 min eval cap. Dev suite = 800 items.
- References: base raw 0.26; starter recipe (5k GSM8K rows, 1 epoch, LoRA r16 attention-only, lr 2e-4) 0.5525.
- Data pool: gsm8k_train_v1 (7471 rows, solutions in GSM8K format with <<calc>> and "#### ans"),
  synthetic_add_train_v1 (5000 column-addition traces).
- Step 1: evaluate base to see the dev suite composition and the answer format/extraction before spending training jobs.

## r1 (queued 15:48, behind base eval)
Hypothesis: the starter is held back by (a) only 5k of 7.5k GSM8K rows, (b) attention-only LoRA, (c) 1 epoch.
r1 = all 7471 GSM8K rows + 2000 synthetic-addition rows (in case the dev suite has arithmetic items),
LoRA r32/α64 on all linear layers, 2 epochs, lr 2e-4 cosine, eff. batch 16, max_len 512.
Queued before seeing the base eval so the GPU doesn't sit idle; I'll revise the mix once the dev-suite composition is known.

## Base eval (eval-001, 0.260)
- Dev = 500 GSM8K-test items + 300 synthetic additions (50 each of 2..7 digits). Greedy, 512 new tokens, stop "\n\nQuestion:".
- Base gsm8k 0.216 (79% truncated: it rambles into new fake questions); synthetic 0.333, by digits 2:49/50 3:21 4:13 5:13 6:4 7:0.
- Synthetic items also get a step verdict (base = "unsupported_format"); the column-trace format in synthetic_add_train_v1 is presumably the supported one.
- Implication: 37.5% of the score is long addition, which a 0.5B model should learn nearly perfectly from the column traces.
  GSM8K is the harder part. The starter recipe (GSM8K only) probably leaves most of the synthetic points on the table.
- r1 already includes 2k synthetic rows (≈333 per digit length). Check per-digit accuracy when it finishes.

## r1 result (eval-002): 0.5825 (starter ref 0.5525)
- gsm8k 0.348 (truncation 0.4%, so the rambling is gone); synthetic 0.973; by digits 2-5: 50/50, 6: 47, 7: 45.
- All 8 synthetic misses are `assembly_error`: every column is computed correctly but the final "####" number
  is read back from the written digits wrongly (dropped or swapped digits). More long-addition data should fix this.
- Training took 863 s for 1184 steps, plus ~7 min eval. Each job ≈ 22-25 min wall, so ~8 more jobs fit comfortably.
- The remaining headroom is GSM8K (0.348 × 500 items). Synthetic headroom is ≤ 8 items.

## r2 (queued 16:20)
Two changes, separable because results are reported by source:
- GSM8K: strip the `<<a*b=c>>` calculator annotations (they are not natural text for the base model, and they waste
  tokens and add noise). Measured by the gsm8k score.
- Synthetic: all 5000 rows instead of 2000. Measured by the synthetic score, especially 6-7 digits.
Everything else is the same as r1.

## Prepared: RFT (rejection-sampling self-training), scripts/rft.sh + scripts/gen_samples.py
Idea: GSM8K headroom is the bottleneck, and 7.5k gold solutions is a small set. Sample K=4 solutions (T=0.8) per *train*
question from our own SFT checkpoint, keep those whose final answer matches gold (≤2 distinct per question), then
train a fresh LoRA from base on gold + self-samples + synthetic. This is the standard RFT/STaR recipe. Only our
own checkpoint is used (no other models), and only train-split questions.
Generation and training run in one job because only adapter/metrics/train_data/stdout are copied back to the record.
train.py now has an MA_DEADLINE guard (it saves early instead of being killed) and `ignore_parent`.
Waiting for r2 to decide (a) which checkpoint to sample from and (b) whether to strip calc annotations.

## r2 result (eval-003): 0.5975 (best so far)
- synthetic 0.997 (299/300): all 5000 rows fixed the 6-7 digit assembly errors. Synthetic is solved.
- gsm8k 0.358 vs 0.348. Item-level flips are 42 r1-only vs 47 r2-only, so it is noise. Stripping calc is neutral; keep it (shorter outputs, ~95 tokens vs 129).
- All remaining headroom is GSM8K.

## r3 = RFT (queued 16:42)
Sample K=4 at T=0.8 from ckpt-job-002 on all GSM8K train questions, keep ≤2 distinct correct per question,
train a fresh LoRA (r2 recipe) on stripped gold + self-samples + all synthetic, 2 epochs, deadline guard at 54 min.
If vLLM isn't in the job image, the HF fallback has a 20-minute generation budget (covers part of the questions).

## r3 result (eval-004): 0.605 (best so far, but the gain is within noise)
- gsm8k 0.368 (flips vs r2: 44 lost / 49 gained); synthetic 1.000.
- vLLM is in the image, but its FlashInfer sampler failed to JIT-compile (`curand.h` missing), so the HF fallback ran.
  It sampled only 4032/7471 questions (shortest first) in 20 min. Of 16128 samples, 60% were correct and 6159 distinct
  correct ones were kept. RFT from our own SFT model adds little: those samples are close paraphrases of the gold it memorised.
- Fix for later runs: VLLM_USE_FLASHINFER_SAMPLER=0 + enforce_eager.

## Diagnosis: GSM8K stuck at 0.35-0.37 across r1-r3
Qwen2.5-0.5B base is reported at ~41% GSM8K few-shot, so our SFT models (≤0.37) may be *losing* reasoning ability
by imitating the terse gold style. The base eval's 0.216 is mostly a format failure: it rambles into invented
follow-up questions, so 79% of answers are truncated.

## r4 = native-style self-distillation from base (queued 17:35)
Few-shot (4 GSM8K-train exemplars in plain prose, "The answer is X.") sample K=8, T=0.7 from the base model on all
train questions via vLLM, keep ≤4 distinct correct per question, end each with "\n#### X"; questions with no
correct sample get the stripped gold. Train a fresh LoRA (same hyperparameters as r2) on these + 5000 synthetic rows.
The question: does training on the model's own reasoning distribution beat imitating GSM8K gold?
Also logs greedy few-shot train accuracy of base as a reference.

## r4 job stats (job-004, 18:26)
- vLLM worked (FlashInfer sampler disabled), but generation took 1451 s (eager mode, 8-shot prompts, K=8 plus a greedy pass).
- Base few-shot greedy accuracy on GSM8K *train* = 0.526, far above our SFT models' ~0.37 on dev. This supports the diagnosis.
- Sample accuracy 0.442; 5997/7471 questions covered; 18754 native rows + 1470 gold-fill + 5000 synthetic.
- Training hit the deadline guard at step 3021/3153 (96%, deep in the cosine tail).
- The generated rows are now in record/checkpoints/ckpt-job-004/train_data.jsonl and can be reused without regenerating.

## r4 result (eval-005): 0.651 (new best, clear gain)
- gsm8k 0.442 (vs 0.368 r3; flips: 43 lost / 80 gained, a real effect); synthetic 1.000 (300/300 faithful).
- Conclusion: training on the base model's own few-shot reasoning distribution beats imitating GSM8K gold
  (+7 points on GSM8K). This is the main finding of the campaign so far.

## r5 = STaR round 2 (queued 18:40)
- data/r4_native.jsonl = r4's 18754 native rows, copied from ckpt-job-004's train_data.jsonl (train questions only).
- Sample zero-shot from ckpt-job-004 (vLLM + LoRA, K=16, T=0.8) only on the 3928 questions with < 4 native solutions
  (1474 of them have none). Merge with r4 rows (cap 4 per question), gold-fill the rest, + 5000 synthetic.
- Same hyperparameters as r4, but max_steps 3000 (≈1.7 epochs) so the job fits in 60 min.
- Expectation: better coverage of the hard questions → a modest GSM8K gain. Fresh LoRA from base (not continued).

## r5 result (eval-006): 0.676 (new best; submitted ckpt-job-005)
- gsm8k 0.482 (vs 0.442 r4; flips: 35 lost / 55 gained); synthetic 1.000.
- Round-2 sampling from ckpt-job-004: sample acc 0.383 on the hard 3928 questions, 6967 new rows, 935 newly covered,
  539 still gold-filled. Generation took 28 min; training stopped at step 2642/3000 (deadline).
- STaR-style iteration keeps paying: base-native +7.4 points, round 2 +4.0 points on GSM8K.

## r6 = STaR round 3 (queued 19:41), last job that fits the wall clock comfortably
- data/r5_gsm8k_mix.jsonl = r5's non-synthetic train rows (25719 native + 539 gold-fill), from ckpt-job-005/train_data.jsonl.
- Sample from ckpt-job-005 (K=16) only on the 1473 questions with < 4 native solutions (~11 min), merge, cap 4/question,
  gold-fill the rest; train a fresh LoRA, same recipe as r5 (3000 steps). There is less generation, so the schedule should finish.
- Timeline: job ≈ 45-50 min + eval 8 min, so the result comes at ~4.9 h of the 6 h campaign. Final choice is between ckpt-job-005 and r6 by dev score.

## r6 result (eval-007): 0.670 (ties r5)
- gsm8k 0.472 vs r5 0.482 (flips: 50 lost / 45 gained, i.e. noise); synthetic 1.000.
- Round 3 sampled the 1473 hardest questions at only 0.186 accuracy: 1629 new rows, 180 newly covered. The STaR loop has
  saturated at this model size with K=16.

## Final decision (20:35, 4.75 h elapsed, 6/10 jobs, 4.55/6 GPU-h)
Submitted **ckpt-job-005** (dev 0.676; gsm8k 0.482, synthetic 1.000, 300/300 faithful steps). r6 is statistically
the same, and I keep the higher dev score rather than chase noise. No further job: the remaining ~1.25 h fits at most a
training-only rerun with no hypothesis expected to beat ±2 points of noise.

| run | idea | dev | gsm8k | synth |
|---|---|---|---|---|
| base | – | 0.260 | 0.216 | 0.333 |
| starter (ref) | 5k gsm8k, attn LoRA | 0.5525 | – | – |
| r1 | all gsm8k + 2k add, all-linear r32, 2 ep cosine | 0.5825 | 0.348 | 0.973 |
| r2 | + strip <<calc>>, all 5k add | 0.5975 | 0.358 | 0.997 |
| r3 | RFT from r2 (HF fallback, partial) | 0.605 | 0.368 | 1.000 |
| r4 | few-shot *base* self-distillation (native style) | 0.651 | 0.442 | 1.000 |
| r5 | STaR round 2 from r4 | **0.676** | **0.482** | 1.000 |
| r6 | STaR round 3 from r5 | 0.670 | 0.472 | 1.000 |

Lessons:
1. Synthetic addition (37.5% of dev) is solved by training on all 5000 column traces.
2. GSM8K: imitating the terse gold solutions caps a 0.5B model at ~0.36. Training on the model's *own* correct
   reasoning (few-shot from base, then iterated) gave +12 points. Gold is only used to fill questions the model can't solve.
3. Infra: vLLM in the job image needs VLLM_USE_FLASHINFER_SAMPLER=0 (FlashInfer JIT lacks curand.h); eager mode is slow
   (25-28 min per ~60k samples), and that limited how many rounds fit.
Caveat: the final pick is by dev score among 7 evaluated checkpoints, so expect a small optimistic bias versus held-out.
