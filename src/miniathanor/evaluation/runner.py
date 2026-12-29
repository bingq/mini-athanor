"""Frozen evaluation runner: generate answers for a suite and score them.

Run as an AI Runtime job by the controller (jobs/eval_entry.py), or locally for tests.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .protocol import PROMPT, STOP, score_item, summarize


def load_model(base: str, revision: str | None, adapter_dir: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base, revision=revision)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype=dtype)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
    if torch.cuda.is_available():
        model.to("cuda")
    model.eval()
    return model, tok


def generate(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int):
    """Greedy decoding with the protocol stop string. Returns (text, n_new_tokens, stopped)."""
    import torch

    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    out = []
    with torch.inference_mode():
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
            gen = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
                stop_strings=[STOP],
                tokenizer=tok,
            )
            new = gen[:, enc["input_ids"].shape[1] :]
            for row in new:
                ids = [t for t in row.tolist() if t != tok.pad_token_id]
                text = tok.decode(ids, skip_special_tokens=True)
                stopped = STOP in text or (tok.eos_token_id in row.tolist())
                out.append((text.split(STOP)[0], len(ids), stopped))
    return out


def run_suite(
    items: list[dict], model, tok, max_new_tokens: int = 512, batch_size: int = 32
) -> tuple[list[dict], dict]:
    t0 = time.time()
    gens = generate(
        model,
        tok,
        [PROMPT.format(question=it["question"]) for it in items],
        max_new_tokens,
        batch_size,
    )
    recs = [
        score_item(it, text, n, max_new_tokens, stopped)
        for it, (text, n, stopped) in zip(items, gens, strict=True)
    ]
    summ = summarize(recs)
    summ["decoding"] = {
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "stop": STOP,
        "batch_size": batch_size,
    }
    summ["eval_seconds"] = round(time.time() - t0, 1)
    return recs, summ


def write_results(out_dir: Path, recs: list[dict], summ: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
