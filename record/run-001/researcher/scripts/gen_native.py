"""Native-style self-distillation from the *base* model (no adapter, no other models).

Few-shot prompts the base model with 4 GSM8K *train* exemplars written in plain prose ending in
"The answer is X.", samples K solutions per train question, keeps those whose answer matches gold
(<= RFT_MAX_PER_Q distinct), and re-ends them with "\n#### X" so the target format matches the gold and
synthetic data. Questions with no correct sample fall back to the stripped gold solution
(RFT_FILL_GOLD=1). Output: $MA_OUTPUT/samples.jsonl and $MA_OUTPUT/gen/metrics.json.
The training step that follows (starter/train.py) writes train_data.jsonl = every row trained on.
"""

import json
import os
import re
import time
from pathlib import Path

K = int(os.environ.get("RFT_K", "8"))
TEMP = float(os.environ.get("RFT_TEMP", "0.7"))
MAX_PER_Q = int(os.environ.get("RFT_MAX_PER_Q", "4"))
FILL_GOLD = os.environ.get("RFT_FILL_GOLD", "1") == "1"
MAX_NEW = 400
SHOT_IDS = ["gsm8k-train-0000", "gsm8k-train-0001", "gsm8k-train-0002", "gsm8k-train-0003"]


def norm(x):
    x = x.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        v = float(x)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return x


ANS = re.compile(r"[Tt]he answer is:?\s*\$?\s*(-?[\d,]*\.?\d+)")


def cut(text):
    """Keep reasoning up to and including the first 'The answer is X'; None if absent."""
    text = text.split("\n\nQuestion:")[0].split("\nQuestion:")[0]
    m = ANS.search(text)
    if not m:
        return None, None
    return text[: m.end()].strip().rstrip(".") + ".", norm(m.group(1))


def gold_prose(sol):
    s = re.sub(r"<<[^>]*>>", "", sol)
    body, ans = s.split("####")
    return body.strip().replace("\n", " ") + f" The answer is {ans.strip()}."


def main():
    t0 = time.time()
    out = Path(os.environ["MA_OUTPUT"])
    (out / "gen").mkdir(parents=True, exist_ok=True)
    base, rev = os.environ["MA_BASE_MODEL"], os.environ.get("MA_BASE_REVISION") or None
    rows = [json.loads(x) for x in
            (Path(os.environ["MA_DATA_DIR"]) / "gsm8k_train_v1.jsonl").read_text().splitlines() if x.strip()]
    byid = {r["id"]: r for r in rows}
    shots = "".join(f"Question: {byid[i]['question']}\nAnswer: {gold_prose(byid[i]['solution'])}\n\n"
                    for i in SHOT_IDS)
    prompts = [shots + f"Question: {r['question']}\nAnswer:" for r in rows]

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams

    llm = LLM(model=base, revision=rev, dtype="bfloat16", gpu_memory_utilization=0.85, seed=0,
              enforce_eager=True, max_model_len=2048)
    sp = SamplingParams(n=K, temperature=TEMP, top_p=0.95, max_tokens=MAX_NEW,
                        stop=["\n\nQuestion:", "\nQuestion:"], seed=0)
    res = llm.generate(prompts, sp)
    # greedy pass too, for a measure of base few-shot train accuracy
    g = llm.generate(prompts, SamplingParams(n=1, temperature=0.0, max_tokens=MAX_NEW,
                                             stop=["\n\nQuestion:", "\nQuestion:"]))
    t_gen = time.time() - t0

    kept, n_cov, n_ok, n_greedy, n_fill = [], 0, 0, 0, 0
    for r, rr, gg in zip(rows, res, g):
        gold = norm(r["answer"])
        n_greedy += cut(gg.outputs[0].text)[1] == gold
        if r["id"] in SHOT_IDS:
            continue
        seen = set()
        for o in rr.outputs:
            body, a = cut(o.text)
            if a is None or a != gold:
                continue
            n_ok += 1
            key = re.sub(r"\s+", " ", body)
            if key in seen or len(seen) >= MAX_PER_Q:
                continue
            seen.add(key)
            kept.append({"id": f"{r['id']}-nat{len(seen)}", "question": r["question"],
                         "solution": f"{body}\n#### {r['answer']}", "answer": r["answer"],
                         "source": "native_self"})
        n_cov += bool(seen)
        if not seen and FILL_GOLD:
            n_fill += 1
            kept.append({"id": f"{r['id']}-gold", "question": r["question"],
                         "solution": re.sub(r"<<[^>]*>>", "", r["solution"]), "answer": r["answer"],
                         "source": "gsm8k_gold_fill"})
    (out / "samples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in kept))
    m = {"backend": "vllm", "K": K, "temp": TEMP, "questions": len(rows),
         "greedy_fewshot_train_acc": round(n_greedy / len(rows), 4), "correct_samples": n_ok,
         "sample_acc": round(n_ok / (K * len(rows)), 4), "questions_covered": n_cov,
         "gold_fill": n_fill, "rows_out": len(kept), "gen_seconds": round(t_gen, 1)}
    (out / "gen" / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m), flush=True)


if __name__ == "__main__":
    main()
