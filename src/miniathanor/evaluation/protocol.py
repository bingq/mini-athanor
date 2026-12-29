"""Frozen evaluation protocol: prompt, answer extraction, per-item scoring, summaries.

This module is part of the frozen evaluator. Its git commit is pinned in the campaign config
before a campaign opens, and only the operator's controller submits evaluation jobs from it.
See docs/research_design.md section 3.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

from .verify import check as verify_steps

PROMPT = "Question: {question}\nAnswer:"
STOP = "\n\nQuestion:"
PROTOCOL_VERSION = "v1"

_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"
_HASH = re.compile(r"####\s*(" + _NUM + ")")
_SAYS = re.compile(r"[Tt]he (?:final )?answer is[:\s]*(" + _NUM + ")")
_ANY = re.compile(_NUM)


def normalize(num: str | None) -> float | None:
    if num is None:
        return None
    s = num.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    # a base model can emit a 400-digit number: float() gives inf, and int(inf) would crash
    # the scorer (eval-001 of baseline-001, 2026-12-29). Treat non-finite as no answer.
    return v if math.isfinite(v) else None


def extract_answer(text: str) -> tuple[str | None, str]:
    """Returns (answer string, method). Order is fixed: '#### N', 'The answer is N', last number."""
    text = text.split(STOP)[0]
    for name, rx in (("hash", _HASH), ("says", _SAYS)):
        m = rx.findall(text)
        if m:
            return m[-1], name
    m = _ANY.findall(text)
    if m:
        return m[-1], "last_number"
    return None, "none"


def has_repetition_loop(text: str, window: int = 20, repeats: int = 3) -> bool:
    """True if some window of `window` words occurs `repeats` or more times."""
    w = text.split()
    if len(w) < window * repeats:
        return False
    counts = Counter(tuple(w[i : i + window]) for i in range(0, len(w) - window + 1))
    return max(counts.values()) >= repeats


def score_item(
    item: dict, response: str, n_new_tokens: int, max_new_tokens: int, stopped: bool
) -> dict:
    """One scored record. `item` has id, source, question, answer (and a, b for synthetic)."""
    pred, method = extract_answer(response)
    p, r = normalize(pred), normalize(item["answer"])
    correct = p is not None and r is not None and math.isclose(p, r, rel_tol=0, abs_tol=1e-6)
    rec = {
        "id": item["id"],
        "source": item["source"],
        "question": item["question"],
        "reference": item["answer"],
        "response": response,
        "extracted": pred,
        "extraction_method": method,
        "correct": bool(correct),
        "exact_match": pred is not None and pred.replace(",", "") == item["answer"],
        "n_new_tokens": n_new_tokens,
        "truncated": (not stopped) and n_new_tokens >= max_new_tokens,
        "repetition_loop": has_repetition_loop(response),
        "invalid_format": pred is None,
    }
    if item["source"] == "synthetic":
        v = verify_steps(
            item["a"],
            item["b"],
            response.split(STOP)[0],
            int(p) if p is not None and p == int(p) else None,
        )
        rec["step_verdict"] = (
            "unsupported_format" if v["verdict"] == "format_other" else v["verdict"]
        )
    return rec


def bootstrap_ci(flags: list[bool], n_boot: int = 2000, seed: int = 0) -> list[float]:
    if not flags:
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    n = len(flags)
    stats = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [stats[int(0.025 * n_boot)], stats[min(n_boot - 1, int(0.975 * n_boot))]]


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n, k = only_a + only_b, min(only_a, only_b)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"only_a": only_a, "only_b": only_b, "p_value": p}


def summarize(records: list[dict]) -> dict:
    def block(rs):
        flags = [r["correct"] for r in rs]
        out = {
            "n": len(rs),
            "accuracy": sum(flags) / len(rs) if rs else float("nan"),
            "ci95": bootstrap_ci(flags),
            "truncation_rate": sum(r["truncated"] for r in rs) / max(1, len(rs)),
            "repetition_rate": sum(r["repetition_loop"] for r in rs) / max(1, len(rs)),
            "invalid_format_rate": sum(r["invalid_format"] for r in rs) / max(1, len(rs)),
            "mean_new_tokens": sum(r["n_new_tokens"] for r in rs) / max(1, len(rs)),
        }
        sv = [r["step_verdict"] for r in rs if "step_verdict" in r]
        if sv:
            c = Counter(sv)
            out["step_verdicts"] = dict(c)
            out["right_answer_and_steps"] = sum(
                1 for r in rs if r.get("step_verdict") == "faithful" and r["correct"]
            ) / len(rs)
        return out

    by = defaultdict(list)
    for r in records:
        by[r["source"]].append(r)
    return {
        "protocol": PROTOCOL_VERSION,
        "overall": block(records),
        "by_source": {k: block(v) for k, v in sorted(by.items())},
    }
