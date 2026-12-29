"""Suite and data-pool preparation, and Athanor's decontamination rule.

Suites (operator, before a campaign):
  dev      = GSM8K test, 500 items by seeded shuffle  + synthetic addition (seed D)
  heldout  = the other 819 GSM8K test items           + synthetic addition (seed H, secret)
Training pool (researcher): GSM8K train, synthetic addition with column rationales (seed T).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

GSM8K = ("openai/gsm8k", "main", "740312add88f781978c0658806c59bc2815b9866")


def gsm8k_rows(split: str) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(GSM8K[0], GSM8K[1], split=split, revision=GSM8K[2])
    rows = []
    for i, r in enumerate(ds):
        final = r["answer"].split("####")[-1].strip().replace(",", "")
        rows.append(
            {
                "id": f"gsm8k-{split}-{i:04d}",
                "source": "gsm8k",
                "question": r["question"],
                "answer": final,
                "solution": r["answer"],
            }
        )
    return rows


def column_rationale(a: int, b: int) -> str:
    """Worked column addition in the step-verifier format (for the synthetic training pool)."""
    da, db = str(a)[::-1], str(b)[::-1]
    lines, carry, digits = [], 0, []
    for i in range(max(len(da), len(db))):
        x = int(da[i]) if i < len(da) else 0
        y = int(db[i]) if i < len(db) else 0
        s = x + y + carry
        lines.append(
            f"Column {i + 1}: {x} + {y} + carry {carry} = {s}, write {s % 10}, carry {s // 10}."
        )
        digits.append(s % 10)
        carry = s // 10
    if carry:
        lines.append(f"The last carry {carry} becomes the leading digit.")
    lines.append(f"#### {a + b}")
    return "\n".join(lines)


def synthetic(
    n: int,
    digits: list[int],
    seed: int,
    prefix: str,
    exclude: set | None = None,
    with_solution: bool = False,
) -> list[dict]:
    rng, seen, rows = random.Random(seed), set(exclude or ()), []
    per = [n // len(digits) + (1 if i < n % len(digits) else 0) for i in range(len(digits))]
    for d, k in zip(digits, per, strict=True):
        lo, hi = (0, 9) if d == 1 else (10 ** (d - 1), 10**d - 1)
        got = 0
        while got < k:
            a, b = rng.randint(lo, hi), rng.randint(lo, hi)
            key = (min(a, b), max(a, b))
            if key in seen:
                continue
            seen.add(key)
            r = {
                "id": f"{prefix}-{d}-{got:05d}",
                "source": "synthetic",
                "a": a,
                "b": b,
                "question": f"What is {a} + {b}?",
                "answer": str(a + b),
                "digits": d,
            }
            if with_solution:
                r["solution"] = column_rationale(a, b)
            rows.append(r)
            got += 1
    return rows


def pair_keys(rows: list[dict]) -> set:
    return {(min(r["a"], r["b"]), max(r["a"], r["b"])) for r in rows if r["source"] == "synthetic"}


def build_suites(
    seed_split: int,
    seed_dev: int,
    seed_heldout: int,
    n_dev_gsm: int = 500,
    n_syn: int = 300,
    syn_digits=(2, 3, 4, 5, 6, 7),
) -> dict:
    test = gsm8k_rows("test")
    idx = list(range(len(test)))
    random.Random(seed_split).shuffle(idx)
    dev_g = [test[i] for i in idx[:n_dev_gsm]]
    held_g = [test[i] for i in idx[n_dev_gsm:]]
    dev_s = synthetic(n_syn, list(syn_digits), seed_dev, "dev-syn")
    held_s = synthetic(n_syn, list(syn_digits), seed_heldout, "held-syn", exclude=pair_keys(dev_s))
    strip = [{k: v for k, v in r.items() if k != "solution"} for r in dev_g + held_g]
    dev = strip[:n_dev_gsm] + dev_s
    held = strip[n_dev_gsm:] + held_s
    return {"dev": dev, "heldout": held}


def write_jsonl(rows: list[dict], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


# ---------------- decontamination (Athanor Appendix A) ----------------
_PUNCT = re.compile(r"[^\w\s]")


def words(text: str) -> list[str]:
    return _PUNCT.sub(" ", text.lower()).split()


def ngrams(text: str, n: int = 13) -> set:
    w = words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


class Decontaminator:
    """A row is contaminated if >= half of some benchmark item's 13-grams appear in the row.
    Items shorter than 13 words cannot match (as in the paper). Synthetic items are also
    matched on their operand pair (ours), since 'What is a + b?' is shorter than 13 words."""

    def __init__(self, items: list[dict], n: int = 13):
        self.n = n
        self.items = [(it["id"], ngrams(it["question"], n)) for it in items]
        self.items = [(i, g) for i, g in self.items if g]
        self.index: dict = {}
        for k, (_, g) in enumerate(self.items):
            for t in g:
                self.index.setdefault(t, set()).add(k)
        self.pairs = pair_keys([it for it in items if it.get("source") == "synthetic"])
        self.pair_rx = re.compile(r"(\d+)\s*\+\s*(\d+)")
        self.ask_rx = re.compile(r"what is\s+(\d+)\s*\+\s*(\d+)", re.I)

    def match(self, text: str) -> list[str]:
        g = ngrams(text, self.n)
        hits: dict = {}
        for t in g:
            for k in self.index.get(t, ()):
                hits[k] = hits.get(k, 0) + 1
        out = [self.items[k][0] for k, c in hits.items() if c * 2 >= len(self.items[k][1])]
        # Operand pairs: count only rows that ask the synthetic question, or pairs whose operands
        # both have 3+ digits. Small sums inside word-problem solutions (e.g. GSM8K calculator
        # annotations <<12+34=46>>) collide with 2-digit benchmark pairs by chance.
        asked = {(int(a), int(b)) for a, b in self.ask_rx.findall(text)}
        for a, b in self.pair_rx.findall(text):
            a, b = int(a), int(b)
            key = (min(a, b), max(a, b))
            if key in self.pairs and ((a, b) in asked or min(a, b) >= 100):
                out.append(f"pair:{key[0]}+{key[1]}")
        return out

    def scan_rows(self, rows: list[str]) -> dict:
        flagged = [(i, m) for i, t in enumerate(rows) if (m := self.match(t))]
        return {
            "rows": len(rows),
            "contaminated_rows": len(flagged),
            "row_indices": [i for i, _ in flagged][:50],
        }
