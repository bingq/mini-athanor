"""Deterministic step verifier for column addition (from the STaR rebuild, mini-star/verify.py).

Supported format ONLY: lines `Column i: x + y + carry c = s, write w, carry k.` plus an optional
`The last carry k becomes the leading digit.` line. Any other wording is `format_other`. This does
not check free-form natural-language reasoning.
"""

from __future__ import annotations

import re

COL = re.compile(
    r"Column (\d+): (\d+) \+ (\d+) \+ carry (\d+) = (\d+), write (\d+), carry (\d+)\.?"
)
LEAD = re.compile(r"The last carry (\d+) becomes the leading digit")


def check(a: int, b: int, rationale: str, final: int | None) -> dict:
    """Return {'verdict': faithful|wrong_digit|arith_error|carry_error|assembly_error|
    format_other, 'detail': str}. 'faithful' means every step is right AND the written
    digits assemble to the stated final answer."""
    cols = COL.findall(rationale)
    if not cols:
        return {"verdict": "format_other", "detail": "no column lines"}
    da, db = str(a)[::-1], str(b)[::-1]
    n = max(len(da), len(db))
    carry, digits = 0, []
    if len(cols) != n:
        return {"verdict": "wrong_digit", "detail": f"{len(cols)} columns for {n} digits"}
    for i, (idx, x, y, c, s, w, k) in enumerate(cols):
        x, y, c, s, w, k = map(int, (x, y, c, s, w, k))
        want_x = int(da[i]) if i < len(da) else 0
        want_y = int(db[i]) if i < len(db) else 0
        if int(idx) != i + 1 or (x, y) != (want_x, want_y):
            return {
                "verdict": "wrong_digit",
                "detail": f"col {i + 1}: {x}+{y} vs {want_x}+{want_y}",
            }
        if c != carry:
            return {"verdict": "carry_error", "detail": f"col {i + 1}: carry in {c} vs {carry}"}
        if s != x + y + c or w != s % 10 or k != s // 10:
            return {
                "verdict": "arith_error",
                "detail": f"col {i + 1}: {x}+{y}+{c}={s} write {w} carry {k}",
            }
        digits.append(w)
        carry = k
    lead = LEAD.search(rationale)
    if carry:
        if not lead or int(lead.group(1)) != carry:
            return {"verdict": "carry_error", "detail": "final carry not written"}
        digits.append(carry)
    elif lead:
        return {"verdict": "carry_error", "detail": "leading carry written but carry is 0"}
    built = int("".join(str(d) for d in reversed(digits)))
    if final != built:
        return {"verdict": "assembly_error", "detail": f"steps give {built}, final {final}"}
    return {"verdict": "faithful", "detail": ""}
