"""Frozen evaluation job entry (submitted only by the controller, from the pinned commit)."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from miniathanor.datasets import read_jsonl  # noqa: E402
from miniathanor.evaluation.runner import load_model, run_suite, write_results  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--suite", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", required=True)
ap.add_argument("--revision", default=None)
ap.add_argument("--adapter", default=None)
ap.add_argument("--max-new-tokens", type=int, default=512)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--limit", type=int, default=0, help="tests only")
a = ap.parse_args()

items = read_jsonl(Path(a.suite))
if a.limit:
    items = items[: a.limit]
model, tok = load_model(a.base, a.revision, a.adapter)
recs, summ = run_suite(items, model, tok, a.max_new_tokens, a.batch_size)
summ.update(checkpoint_adapter=a.adapter, base=a.base, revision=a.revision, n_items=len(items))
write_results(Path(a.out), recs, summ)
print(json.dumps(summ["overall"]))
