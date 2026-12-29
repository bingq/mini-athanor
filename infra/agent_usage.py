"""Copy the researcher's Claude Code transcripts into the record and total token usage.

Claude Code documents its transcript format as internal and version-specific, so this is best
effort: it sums `message.usage` fields of assistant entries, deduplicated by message id.
Usage: python infra/agent_usage.py --workspace W --record R
"""

import argparse
import json
import re
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--workspace", required=True)
ap.add_argument("--record", required=True)
a = ap.parse_args()
proj = Path.home() / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", a.workspace)
dst = Path(a.record) / "transcripts"
dst.mkdir(parents=True, exist_ok=True)
tot = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 0,
}
seen, models, files = set(), {}, 0
for f in sorted(proj.glob("*.jsonl")) if proj.exists() else []:
    shutil.copy(f, dst / f.name)
    files += 1
    for line in f.read_text(errors="ignore").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = e.get("message") if isinstance(e, dict) else None
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        mid = msg.get("id") or e.get("uuid")
        if mid in seen:
            continue
        seen.add(mid)
        u = msg.get("usage") or {}
        for k in tot:
            tot[k] += int(u.get(k) or 0)
        models[msg.get("model")] = models.get(msg.get("model"), 0) + 1
out = {
    "transcript_files": files,
    "assistant_messages": len(seen),
    "models": models,
    **tot,
    "source": str(proj),
}
(Path(a.record) / "agent_usage.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out))
