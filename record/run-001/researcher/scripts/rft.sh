#!/usr/bin/env bash
# RFT in one job: sample from $MA_PARENT_ADAPTER, then train a fresh LoRA from base on gold + correct self-samples + synthetic.
set -euo pipefail
START=$(date +%s)
export MA_DEADLINE=$((START + ${RFT_TOTAL_MIN:-54} * 60))
python scripts/gen_samples.py
mkdir -p "$MA_OUTPUT/gen" && mv "$MA_OUTPUT/metrics.json" "$MA_OUTPUT/gen/metrics.json"
rm -rf "$MA_OUTPUT/adapter"
python - "$1" <<'PY'
import os, sys, yaml
r = yaml.safe_load(open(sys.argv[1]))
r["ignore_parent"] = True
r["data"]["mix"].append({"path": os.path.join(os.environ["MA_OUTPUT"], "samples.jsonl")})
yaml.safe_dump(r, open(os.path.join(os.environ["MA_OUTPUT"], "recipe_resolved.yaml"), "w"))
PY
python starter/train.py --recipe "$MA_OUTPUT/recipe_resolved.yaml"
python - <<'PY'
import json, os
o = os.environ["MA_OUTPUT"]
m = json.load(open(f"{o}/metrics.json")); m["generation"] = json.load(open(f"{o}/gen/metrics.json"))
json.dump(m, open(f"{o}/metrics.json", "w"), indent=2)
PY
