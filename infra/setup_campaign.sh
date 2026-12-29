#!/usr/bin/env bash
# Operator: create an AI Runtime campaign end to end (no GPU is used here).
# Usage: infra/setup_campaign.sh <name> <budget.yaml>
# Steps: campaign init (pins the evaluator at HEAD), point the model at the chunked workspace cache,
# upload the data pool, create the record branch and push it.
set -euo pipefail
N="$1"; B="$2"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
P=<profile>
WSU=/Workspace/Users/<your-user>/mini-athanor
C=/srv/mini-athanor/campaigns/$N; W=/srv/mini-athanor/workspaces/$N
MODEL_CACHE=$WSU/models/Qwen2.5-0.5B-060db649
"$HERE/.venv/bin/miniathanor" --json campaign init --dir "$C" --name "$N" --workspace "$W" \
  --executor air --profile "$P" --persist-root "$WSU/$N/jobs" \
  --data-pool-remote "$WSU/$N/data_pool" --budget "$B" | grep '^{'
"$HERE/.venv/bin/python" -I - "$C" "$MODEL_CACHE" <<'PY'
import sys, yaml, pathlib
c, cache = pathlib.Path(sys.argv[1]), sys.argv[2]
cfg = yaml.safe_load((c / "config.yaml").read_text())
cfg["model"]["workspace_dir"] = cache          # name/revision stay as the provenance record
(c / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
print("model cache:", cache)
PY
databricks workspace mkdirs "$WSU/$N/data_pool" -p "$P"
databricks workspace mkdirs "$WSU/$N/jobs" -p "$P"
for f in "$C"/data_pool/*.jsonl; do
  databricks workspace import "$WSU/$N/data_pool/$(basename "$f")" --file "$f" --format AUTO \
    --overwrite -p "$P"
done
cd "$C/record"
git init -q -b "$N"
git remote add origin https://github.com/<records-repo>.git
git config user.name mini-athanor-controller
git config user.email <your-user>
git add -A && git commit -q -m "$N init"
git push -q -u origin "$N"
# refresh the read-only CLI copy the researcher uses
git -C /srv/mini-athanor/env pull -q
echo "campaign $N ready at $C (workspace $W)"
