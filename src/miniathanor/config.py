"""Campaign configuration (operator-owned) and budget arithmetic."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_BUDGET = {
    "max_campaign_hours": 6,
    "max_training_jobs": 10,
    "max_concurrent_gpu_jobs": 1,
    "max_job_runtime_minutes": 60,
    "max_gpu_hours": 6,
    "max_eval_minutes": 30,
}


@dataclass
class Campaign:
    root: Path
    cfg: dict

    @classmethod
    def load(cls, root: Path) -> Campaign:
        root = Path(root)
        cfg = yaml.safe_load((root / "config.yaml").read_text())
        cfg["budget"] = {**DEFAULT_BUDGET, **(cfg.get("budget") or {})}
        return cls(root, cfg)

    @property
    def record(self) -> Path:
        return self.root / "record"

    @property
    def requests(self) -> Path:
        return self.root / "requests"

    @property
    def budget(self) -> dict:
        return self.cfg["budget"]

    @property
    def workspace(self) -> Path:
        return Path(self.cfg["research_workspace"])


def iso_to_epoch(ts: str) -> float:
    return time.mktime(time.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone


def gpu_seconds_used(state) -> float:
    """Finished runs: AI Runtime duration_seconds (elapsed, includes start-up). Active runs:
    elapsed since submission. This is job time, not billed GPU time (not visible to us)."""
    total = 0.0
    now = time.time()
    for w in list(state.jobs.values()) + list(state.evals.values()):
        if w.get("duration_seconds") is not None:
            total += float(w["duration_seconds"])
        elif w.get("submitted_ts") and w["state"] in ("SUBMITTED", "PENDING", "RUNNING"):
            total += now - iso_to_epoch(w["submitted_ts"])
    return total


def budget_report(campaign: Campaign, state) -> dict:
    b = campaign.budget
    used = gpu_seconds_used(state)
    started = state.campaign.get("start_ts")
    hours = (time.time() - iso_to_epoch(started)) / 3600 if started else 0.0
    # operator retries after platform failures do not use the researcher's job allowance
    n_train = sum(
        1 for j in state.jobs.values() if j["state"] != "REJECTED" and not j.get("retry_of")
    )
    return {
        "gpu_hours_used": round(used / 3600, 3),
        "gpu_hours_max": b["max_gpu_hours"],
        "campaign_hours_elapsed": round(hours, 3),
        "campaign_hours_max": b["max_campaign_hours"],
        "training_jobs_used": n_train,
        "training_jobs_max": b["max_training_jobs"],
    }


def can_launch(
    campaign: Campaign, state, minutes_needed: float, operator: bool = False, kind: str = ""
) -> tuple[bool, str]:
    """Operator work (the sealed held-out evaluation) runs after the campaign closes and is
    reported separately, so only the one-GPU limit applies to it."""
    if operator:
        if len(state.active()) >= campaign.budget["max_concurrent_gpu_jobs"]:
            return False, "a GPU job is already running"
        return True, "ok"
    r = budget_report(campaign, state)
    # Reserve a realistic duration, not the worst-case limit: 1.25x the longest finished run of
    # the same kind, capped by the limit (dry-001: a 6-minute eval was blocked for 18 minutes
    # because its 20-minute limit was reserved).
    if kind:
        seen = [
            w["duration_seconds"] / 60
            for w in (state.jobs if kind == "job" else state.evals).values()
            if w.get("state") == "SUCCESS" and w.get("duration_seconds")
        ]
        if seen:
            minutes_needed = min(minutes_needed, 1.25 * max(seen))
    if state.campaign.get("status") != "open":
        return False, "campaign is not open"
    if r["campaign_hours_elapsed"] >= r["campaign_hours_max"]:
        return False, "campaign time budget exhausted"
    if r["gpu_hours_used"] + minutes_needed / 60 > r["gpu_hours_max"]:
        return False, (
            f"GPU budget: used {r['gpu_hours_used']} h, next job may need "
            f"{minutes_needed / 60:.2f} h of {r['gpu_hours_max']} h"
        )
    if len(state.active()) >= campaign.budget["max_concurrent_gpu_jobs"]:
        return False, "a GPU job is already running"
    return True, "ok"
