"""STaR round 2: sample zero-shot from our own checkpoint ($MA_PARENT_ADAPTER = ckpt-job-004) on GSM8K *train*
questions that have < MAX_PER_Q correct native solutions in data/r4_native.jsonl, keep correct + distinct ones,
merge with r4's native rows (cap MAX_PER_Q per question), gold-fill questions still uncovered.
Writes $MA_OUTPUT/samples.jsonl and $MA_OUTPUT/gen/metrics.json. No other models are used.
"""

import collections
import json
import os
import re
import time
from pathlib import Path

K = int(os.environ.get("RFT_K", "16"))
TEMP = float(os.environ.get("RFT_TEMP", "0.8"))
MAX_PER_Q = int(os.environ.get("RFT_MAX_PER_Q", "4"))
MAX_NEW = 400
PROMPT = "Question: {question}\nAnswer:"
ANS = re.compile(r"####\s*\$?(-?[\d,]*\.?\d+)")


def norm(x):
    x = x.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        v = float(x)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return x


def main():
    t0 = time.time()
    out = Path(os.environ["MA_OUTPUT"])
    (out / "gen").mkdir(parents=True, exist_ok=True)
    base, rev = os.environ["MA_BASE_MODEL"], os.environ.get("MA_BASE_REVISION") or None
    parent = os.environ["MA_PARENT_ADAPTER"]
    rows = [json.loads(x) for x in
            (Path(os.environ["MA_DATA_DIR"]) / "gsm8k_train_v1.jsonl").read_text().splitlines() if x.strip()]
    prev_path = os.environ.get("RFT_PREV", "data/r4_native.jsonl")
    prev = [json.loads(x) for x in Path(prev_path).read_text().splitlines() if x.strip()]
    have = collections.defaultdict(list)
    for p in prev:
        if p.get("source") == "native_self":
            have[re.sub(r"-(nat|s)\d+$", "", p["id"])].append(p["solution"])
    todo = [r for r in rows if len(have[r["id"]]) < MAX_PER_Q]
    print(f"sampling {len(todo)} questions x {K}", flush=True)

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=base, revision=rev, dtype="bfloat16", gpu_memory_utilization=0.85, seed=0,
              enforce_eager=True, enable_lora=True, max_lora_rank=32, max_model_len=1024)
    sp = SamplingParams(n=K, temperature=TEMP, top_p=0.95, max_tokens=MAX_NEW,
                        stop=["\n\nQuestion:", "\nQuestion:"], seed=0)
    res = llm.generate([PROMPT.format(question=r["question"]) for r in todo], sp,
                       lora_request=LoRARequest("p", 1, parent))
    t_gen = time.time() - t0

    n_ok, n_new, newly_cov = 0, 0, 0
    for r, rr in zip(todo, res):
        gold = norm(r["answer"])
        sols = have[r["id"]]
        was_cov = bool(sols)
        seen = {re.sub(r"\s+", " ", s) for s in sols}
        for o in rr.outputs:
            m = ANS.search(o.text)
            if not m or norm(m.group(1)) != gold:
                continue
            n_ok += 1
            body = o.text[: m.start()].strip()
            sol = f"{body}\n#### {r['answer']}"
            key = re.sub(r"\s+", " ", sol)
            if key in seen or len(sols) >= MAX_PER_Q:
                continue
            seen.add(key)
            sols.append(sol)
            n_new += 1
        newly_cov += (not was_cov) and bool(sols)

    kept, n_fill = [], 0
    for r in rows:
        sols = have[r["id"]][:MAX_PER_Q]
        for j, s in enumerate(sols):
            kept.append({"id": f"{r['id']}-s{j + 1}", "question": r["question"], "solution": s,
                         "answer": r["answer"], "source": "native_self"})
        if not sols:
            n_fill += 1
            kept.append({"id": f"{r['id']}-gold", "question": r["question"],
                         "solution": re.sub(r"<<[^>]*>>", "", r["solution"]), "answer": r["answer"],
                         "source": "gsm8k_gold_fill"})
    (out / "samples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in kept))
    m = {"backend": "vllm", "K": K, "temp": TEMP, "questions_sampled": len(todo),
         "sample_acc": round(n_ok / max(1, K * len(todo)), 4), "new_rows": n_new,
         "newly_covered": newly_cov, "gold_fill": n_fill, "rows_out": len(kept),
         "gen_seconds": round(t_gen, 1)}
    (out / "gen" / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m), flush=True)


if __name__ == "__main__":
    main()
