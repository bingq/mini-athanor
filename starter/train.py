"""Starter SFT program (LoRA, response-only loss). The researcher may edit or replace this file.

Contract with the environment (see docs/architecture.md, "Job contract"):
  inputs : env MA_RECIPE (recipe path in this snapshot), MA_BASE_MODEL, MA_BASE_REVISION,
           MA_PARENT_ADAPTER (empty for base), MA_DATA_DIR (data pool directory)
  outputs: $MA_OUTPUT/adapter/ (PEFT adapter), $MA_OUTPUT/metrics.json,
           $MA_OUTPUT/train_data.jsonl (exactly the rows trained on; scanned for contamination)

The prompt matches the frozen evaluator: "Question: {question}\nAnswer:" then the target.
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import yaml

PROMPT = "Question: {question}\nAnswer:"
IGNORE = -100


def load_rows(recipe: dict) -> list[dict]:
    d = recipe["data"]
    path = (
        Path(d["path"])
        if d.get("path")
        else Path(os.environ["MA_DATA_DIR"]) / f"{d['dataset']}.jsonl"
    )
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    random.Random(recipe.get("seed", 0)).shuffle(rows)
    return rows[: d.get("max_samples") or len(rows)]


def encode(tok, row: dict, max_len: int):
    p = tok(PROMPT.format(question=row["question"]), add_special_tokens=False)["input_ids"]
    r = tok(" " + row["solution"].strip(), add_special_tokens=False)["input_ids"] + [
        tok.eos_token_id
    ]
    if len(p) + len(r) > max_len:
        return None
    return {"input_ids": p + r, "labels": [IGNORE] * len(p) + r}


def collate(batch, pad_id):
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = [b["input_ids"] + [pad_id] * (n - len(b["input_ids"])) for b in batch]
    lab = [b["labels"] + [IGNORE] * (n - len(b["labels"])) for b in batch]
    att = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
    return {
        "input_ids": torch.tensor(ids),
        "labels": torch.tensor(lab),
        "attention_mask": torch.tensor(att),
    }


def main() -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default=os.environ.get("MA_RECIPE"))
    args = ap.parse_args()
    recipe = yaml.safe_load(Path(args.recipe).read_text())
    t, lo = recipe["training"], recipe["lora"]
    out = Path(os.environ["MA_OUTPUT"])
    out.mkdir(parents=True, exist_ok=True)
    seed = recipe.get("seed", 0)
    torch.manual_seed(seed)

    base, rev = os.environ["MA_BASE_MODEL"], os.environ.get("MA_BASE_REVISION") or None
    tok = AutoTokenizer.from_pretrained(base, revision=rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, revision=rev, dtype=dtype)
    if cuda:
        model.to("cuda")
    parent = os.environ.get("MA_PARENT_ADAPTER")
    if parent:
        model = PeftModel.from_pretrained(model, parent, is_trainable=True)
    else:
        names = {n.split(".")[-1] for n, _ in model.named_modules()}
        targets = [
            m
            for m in lo.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
            if m in names
        ]
        model = get_peft_model(
            model,
            LoraConfig(
                r=lo["rank"],
                lora_alpha=lo["alpha"],
                lora_dropout=lo.get("dropout", 0.0),
                target_modules=targets,
                task_type="CAUSAL_LM",
            ),
        )

    rows = load_rows(recipe)
    used, examples = [], []
    for r in rows:
        e = encode(tok, r, t.get("max_seq_length", 1024))
        if e is not None:
            examples.append(e)
            used.append(r)
    (out / "train_data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in used))

    bs, accum = t.get("batch_size", 4), t.get("gradient_accumulation_steps", 4)
    steps = t.get("max_steps") or math.ceil(len(examples) * t.get("epochs", 1) / (bs * accum))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["learning_rate"], weight_decay=t.get("weight_decay", 0))
    warm = t.get("warmup_steps", 0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) if warm else 1.0
    )
    model.train()
    model.config.use_cache = False
    rng, order, losses, t0 = random.Random(seed), [], [], time.time()
    dev = next(model.parameters()).device
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(accum):
            if len(order) < bs:
                more = list(range(len(examples)))
                rng.shuffle(more)
                order += more
            idx, order = order[:bs], order[bs:]
            batch = {
                k: v.to(dev)
                for k, v in collate([examples[i] for i in idx], tok.pad_token_id).items()
            }
            loss = model(**batch).loss / accum
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(tot)
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            print(f"step {step + 1}/{steps} loss {tot:.4f}", flush=True)
    model.save_pretrained(out / "adapter")
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "steps": steps,
                "examples": len(examples),
                "rows_skipped_too_long": len(rows) - len(used),
                "loss_first": losses[0] if losses else None,
                "loss_last": losses[-1] if losses else None,
                "losses": losses,
                "train_seconds": round(time.time() - t0, 1),
                "recipe": recipe,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
