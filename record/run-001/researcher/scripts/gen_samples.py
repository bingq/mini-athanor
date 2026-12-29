"""Self-sampling for rejection-sampling fine-tuning (RFT / STaR-style).

Loads base + $MA_PARENT_ADAPTER (our own checkpoint), samples K solutions per GSM8K *train*
question at temperature T, keeps the ones whose "#### X" matches the gold answer, and writes them
to $MA_OUTPUT/samples.jsonl. Nothing is trained: the output adapter is a copy of the parent and
train_data.jsonl is empty. No other models are used.
"""

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

PROMPT = "Question: {question}\nAnswer:"
K = int(os.environ.get("RFT_K", "4"))
TEMP = float(os.environ.get("RFT_TEMP", "0.8"))
MAX_NEW = 400
BUDGET_S = float(os.environ.get("RFT_BUDGET_S", str(40 * 60)))


def norm(x: str):
    x = x.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        v = float(x)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return x


def extract(text: str):
    m = re.search(r"####\s*([-\d.,$]+)", text)
    return norm(m.group(1)) if m else None


def clean(text: str) -> str:
    text = text.split("\n\nQuestion:")[0]
    m = re.search(r"####\s*[-\d.,$]+", text)
    return text[: m.end()].strip() if m else text.strip()


def main():
    t0 = time.time()
    out = Path(os.environ["MA_OUTPUT"])
    out.mkdir(parents=True, exist_ok=True)
    base, rev = os.environ["MA_BASE_MODEL"], os.environ.get("MA_BASE_REVISION") or None
    parent = os.environ.get("MA_PARENT_ADAPTER")
    assert parent, "needs --parent"
    rows = [
        json.loads(x)
        for x in (Path(os.environ["MA_DATA_DIR"]) / "gsm8k_train_v1.jsonl").read_text().splitlines()
        if x.strip()
    ]
    prompts = [PROMPT.format(question=r["question"]) for r in rows]
    gens = None  # list[list[str]] aligned with rows
    backend = None
    try:
        # job-003: FlashInfer's sampling kernel failed to JIT-compile (curand.h missing) -> use torch sampler
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        llm = LLM(model=base, revision=rev, enable_lora=True, max_lora_rank=64, dtype="bfloat16",
                  gpu_memory_utilization=0.85, seed=0, enforce_eager=True)
        sp = SamplingParams(n=K, temperature=TEMP, top_p=0.95, max_tokens=MAX_NEW,
                            stop=["\n\nQuestion:", "\nQuestion:"], seed=0)
        res = llm.generate(prompts, sp, lora_request=LoRARequest("p", 1, parent))
        gens = [[o.text for o in r.outputs] for r in res]
        backend = "vllm"
    except Exception as e:  # noqa: BLE001
        print(f"vllm unavailable ({type(e).__name__}: {e}); falling back to HF generate", flush=True)

    if gens is None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        backend = "hf"
        tok = AutoTokenizer.from_pretrained(base, revision=rev, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(base, revision=rev, dtype=torch.bfloat16).cuda()
        model = PeftModel.from_pretrained(model, parent).merge_and_unload().eval()
        torch.manual_seed(0)
        gens = [[] for _ in rows]
        order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
        B = int(os.environ.get("RFT_BATCH", "64"))  # prompts per batch; x K sequences
        for s in range(0, len(order), B):
            if time.time() - t0 > BUDGET_S:
                print(f"time budget hit after {s} prompts", flush=True)
                break
            idx = order[s : s + B]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                o = model.generate(**enc, do_sample=True, temperature=TEMP, top_p=0.95,
                                   max_new_tokens=MAX_NEW, num_return_sequences=K,
                                   pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            txt = tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, i in enumerate(idx):
                gens[i] = txt[j * K : (j + 1) * K]
            if (s // B) % 10 == 0:
                print(f"{s + len(idx)}/{len(rows)} prompts, {time.time() - t0:.0f}s", flush=True)

    kept, n_q_any, n_samples, n_correct = [], 0, 0, 0
    for r, g in zip(rows, gens):
        seen, any_ok = set(), False
        for t in g:
            n_samples += 1
            c = clean(t)
            if extract(c) is not None and extract(c) == norm(r["answer"]):
                n_correct += 1
                any_ok = True
                key = re.sub(r"\s+", " ", c)
                if key not in seen and len(seen) < int(os.environ.get("RFT_MAX_PER_Q", "2")):
                    seen.add(key)
                    kept.append({"id": r["id"] + f"-rft{len(seen)}", "question": r["question"],
                                 "solution": c, "answer": r["answer"], "source": "rft_self"})
        n_q_any += any_ok
    (out / "samples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in kept))
    shutil.copytree(parent, out / "adapter", dirs_exist_ok=True)
    (out / "train_data.jsonl").write_text("")
    m = {"backend": backend, "K": K, "temp": TEMP, "questions": len(rows),
         "questions_sampled": sum(1 for g in gens if g), "samples": n_samples,
         "correct": n_correct, "questions_with_correct": n_q_any, "kept_unique": len(kept),
         "seconds": round(time.time() - t0, 1)}
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m), flush=True)


if __name__ == "__main__":
    sys.exit(main())
