"""The research record: an append-only journal plus derived state.

Athanor Appendix A: "A request's journal line is written first, before the request starts
anything." Every state below is derived by replaying `journal.jsonl`, so a controller restart
or a new researcher session sees the same history.

Layout of a campaign directory (operator-owned):
    config.yaml          campaign goal, budget, evaluator commit, suite hashes
    record/journal.jsonl one JSON object per line (this module)
    record/results/      evaluation summaries and per-item answers (copied from jobs)
    record/checkpoints/  adapter copies (durable, in Git)
    record/events.jsonl  short lines for the researcher's Monitor
    requests/            spool directory the researcher may write to
    heldout/             operator only (mode 0700)
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

ACTORS = {"researcher", "environment", "operator"}


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Journal:
    def __init__(self, record_dir: Path):
        self.dir = Path(record_dir)
        self.path = self.dir / "journal.jsonl"
        self.events = self.dir / "events.jsonl"

    def append(self, _actor: str, _kind: str, _id: str | None = None, /, **data) -> dict:
        """Positional-only actor/kind/id, so data fields named 'kind' or 'id' cannot clash."""
        if _actor not in ACTORS:
            raise ValueError(f"unknown actor {_actor}")
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            seq = sum(1 for _ in f)
            entry = {
                "seq": seq,
                "ts": now_iso(),
                "actor": _actor,
                "kind": _kind,
                "id": _id,
                "data": data,
            }
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
            fcntl.flock(f, fcntl.LOCK_UN)
        return entry

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]

    def event(self, text: str, **data) -> None:
        """One short line for the researcher's Monitor (`miniathanor events --follow`)."""
        with open(self.events, "a") as f:
            f.write(json.dumps({"ts": now_iso(), "event": text, **data}) + "\n")


@dataclass
class State:
    campaign: dict = field(default_factory=dict)
    jobs: dict = field(default_factory=dict)  # job_id -> dict
    evals: dict = field(default_factory=dict)  # eval_id -> dict
    checkpoints: dict = field(default_factory=dict)  # ckpt_id -> dict (parents list)
    submitted: str | None = None
    rejected: list = field(default_factory=list)
    processed_requests: set = field(default_factory=set)

    def lineage(self, ckpt_id: str) -> list[dict]:
        """All ancestors of a checkpoint, nearest first (DAG walk, deduplicated)."""
        out, seen, stack = [], set(), [ckpt_id]
        while stack:
            c = stack.pop(0)
            if c in seen or c not in self.checkpoints:
                continue
            seen.add(c)
            out.append(self.checkpoints[c])
            stack.extend(self.checkpoints[c].get("parents", []))
        return out

    def queue(self) -> list[dict]:
        work = [j for j in self.jobs.values() if j["state"] == "QUEUED"]
        work += [e for e in self.evals.values() if e["state"] == "QUEUED"]
        return sorted(work, key=lambda w: w["queued_seq"])

    def active(self) -> list[dict]:
        live = {"SUBMITTED", "PENDING", "RUNNING"}
        return [
            w for w in list(self.jobs.values()) + list(self.evals.values()) if w["state"] in live
        ]


TERMINAL = {"SUCCESS", "FAILED", "CANCELED", "TIMEDOUT", "REJECTED", "ERROR"}


def replay(entries: list[dict]) -> State:
    s = State()
    s.checkpoints["base"] = {"id": "base", "parents": [], "kind": "base"}
    for e in entries:
        k, i, d = e["kind"], e["id"], e["data"]
        if k == "campaign_init":
            s.campaign = {**d, "status": "initialized", "init_ts": e["ts"]}
        elif k == "campaign_start":
            s.campaign.update(status="open", start_ts=e["ts"])
        elif k == "campaign_stop":
            s.campaign.update(status="closed", stop_ts=e["ts"])
        elif k == "base_checkpoint":
            s.checkpoints["base"].update(d)
        elif k == "request":
            s.processed_requests.add(d.get("request_file"))
        elif k == "request_rejected":
            s.processed_requests.add(d.get("request_file"))
            s.rejected.append({"seq": e["seq"], **d})
        elif k in ("job_queued", "eval_queued"):
            table = s.jobs if k == "job_queued" else s.evals
            table[i] = {"id": i, "state": "QUEUED", "queued_seq": e["seq"], **d}
        elif k in ("job_state", "eval_state"):
            table = s.jobs if k == "job_state" else s.evals
            table[i].update(state=d["state"], **{x: y for x, y in d.items() if x != "state"})
        elif k == "checkpoint_registered":
            s.checkpoints[i] = {"id": i, **d}
        elif k == "checkpoint_submitted":
            s.submitted = i
        elif k == "checkpoint_flagged":
            s.checkpoints[i].setdefault("flags", []).append(d)
    return s


def load_state(record_dir: Path) -> State:
    return replay(Journal(record_dir).entries())
