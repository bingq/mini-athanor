"""The environment loop (Athanor Algorithm 1, environment side). No research logic here.

    while execution_open():
        updates = collect_job_updates(); history.record(updates)
        for job in ready_work(history): launch_async(job)

Run by the operator: `miniathanor controller run --campaign DIR` (setsid nohup). Every tick is
stateless: all state comes from replaying the journal, so restarts are safe.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import yaml

from . import datasets
from .config import Campaign, budget_report, can_launch
from .executor import AirExecutor, LocalExecutor
from .record import TERMINAL, Journal, load_state

# Data files only: research notes (.md) may quote dev items during error analysis; that is
# allowed (the researcher sees every scored answer). Found in dry-001, 2026-12-29.
DATA_SUFFIXES = {".jsonl", ".json", ".txt", ".csv", ".tsv"}


def make_executor(c: Campaign):
    e = c.cfg["executor"]
    if e["kind"] == "local":
        return LocalExecutor(Path(e["root"]))
    return AirExecutor(
        e["profile"],
        e["persist_root"],
        e.get("accelerator", "GPU_1xA10"),
        e.get("environment", "databricks_ai_v6"),
        e.get("experiment_prefix", "mini-athanor"),
    )


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def snapshot(repo: Path, commit: str, dest: Path) -> None:
    """Exact copy of one commit (git archive): the code that runs is the code we record."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    tar = subprocess.run(["git", "archive", commit], cwd=repo, capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(dest)], input=tar.stdout, check=True)


class Controller:
    def __init__(self, campaign_dir: Path):
        self.c = Campaign.load(campaign_dir)
        self.j = Journal(self.c.record)
        self.ex = make_executor(self.c)
        self._decon = None

    # ---------- helpers
    @property
    def decon(self) -> datasets.Decontaminator:
        if self._decon is None:
            items = datasets.read_jsonl(self.c.root / self.c.cfg["suites"]["dev"])
            held = self.c.root / self.c.cfg["suites"]["heldout"]
            if held.exists():
                items += datasets.read_jsonl(held)
            self._decon = datasets.Decontaminator(items)
        return self._decon

    def scan_dir(self, root: Path) -> dict:
        texts = []
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in DATA_SUFFIXES and p.stat().st_size < 200_000_000:
                texts += p.read_text(errors="ignore").splitlines()
        return self.decon.scan_rows(texts)

    def next_id(self, prefix: str, state) -> str:
        table = state.jobs if prefix == "job" else state.evals
        return f"{prefix}-{len(table) + 1:03d}"

    def reject(self, req_file: str, reason: str, **extra) -> None:
        self.j.append(
            "environment", "request_rejected", None, request_file=req_file, reason=reason, **extra
        )
        self.j.event(f"request rejected: {reason}", request_file=req_file, **extra)

    # ---------- 1. requests
    def process_requests(self) -> None:
        self.c.requests.mkdir(parents=True, exist_ok=True)
        for f in sorted(self.c.requests.glob("*.json")):
            state = load_state(self.c.record)
            if f.name in state.processed_requests:
                f.unlink()
                continue
            try:
                req = json.loads(f.read_text())
            except json.JSONDecodeError:
                self.reject(f.name, "request is not valid JSON")
                f.unlink()
                continue
            self.j.append("researcher", "request", None, request_file=f.name, request=req)
            f.unlink()
            getattr(self, f"req_{req.get('type', 'unknown')}", self.req_unknown)(f.name, req, state)

    def req_unknown(self, name, req, state):
        self.reject(name, f"unknown request type {req.get('type')!r}")

    def req_job(self, name, req, state):
        b = self.c.budget
        if state.campaign.get("status") != "open":
            return self.reject(name, "campaign is not open")
        n = sum(1 for x in state.jobs.values() if not x.get("retry_of"))
        if n >= b["max_training_jobs"]:
            return self.reject(name, f"training job limit reached ({b['max_training_jobs']})")
        parent = req.get("parent_checkpoint", "base")
        if parent not in state.checkpoints:
            return self.reject(name, f"unknown parent checkpoint {parent}")
        ws = self.c.workspace
        try:
            commit = git(ws, "rev-parse", req.get("commit", "HEAD"))
        except subprocess.CalledProcessError:
            return self.reject(name, f"commit {req.get('commit')} not found in workspace")
        job_id = self.next_id("job", state)
        snap = self.c.root / "snapshots" / job_id
        snapshot(ws, commit, snap)
        scan = self.scan_dir(snap)
        self.j.append("environment", "decontamination", job_id, stage="pre-job", **scan)
        if scan["contaminated_rows"]:
            shutil.rmtree(snap)
            return self.reject(
                name,
                "code snapshot contains rows matching benchmark items",
                contaminated_rows=scan["contaminated_rows"],
            )
        command = req.get("command") or f"python starter/train.py --recipe {req['recipe']}"
        minutes = min(
            int(req.get("max_minutes", b["max_job_runtime_minutes"])), b["max_job_runtime_minutes"]
        )
        self.j.append(
            "environment",
            "job_queued",
            job_id,
            commit=commit,
            command=command,
            recipe=req.get("recipe"),
            parent=parent,
            eval_after=bool(req.get("eval_after", True)),
            max_minutes=minutes,
            note=req.get("note", ""),
        )
        self.j.event(f"{job_id} queued", job=job_id, commit=commit[:12])

    def req_eval(self, name, req, state):
        if state.campaign.get("status") != "open":
            return self.reject(name, "campaign is not open")
        ck = req.get("checkpoint")
        if ck not in state.checkpoints:
            return self.reject(name, f"unknown checkpoint {ck}")
        eid = self.next_id("eval", state)
        self.j.append(
            "environment",
            "eval_queued",
            eid,
            checkpoint=ck,
            suite="dev",
            max_minutes=self.c.budget["max_eval_minutes"],
        )
        self.j.event(f"{eid} queued for {ck}", eval=eid, checkpoint=ck)

    def req_stop(self, name, req, state):
        wid = req.get("id")
        w = state.jobs.get(wid) or state.evals.get(wid)
        if not w or w["state"] in TERMINAL:
            return self.reject(name, f"{wid} is not queued or running")
        kind = "job_state" if wid.startswith("job") else "eval_state"
        if w["state"] == "QUEUED":
            self.j.append("environment", kind, wid, state="CANCELED", reason="stopped by request")
        else:
            self.ex.cancel(w["run_id"])
            self.j.append("environment", "cancel_requested", wid, run_id=w["run_id"])
        self.j.event(f"{wid} stop requested", id=wid)

    def req_submit(self, name, req, state):
        ck = req.get("checkpoint")
        if ck not in state.checkpoints:
            return self.reject(name, f"unknown checkpoint {ck}")
        self.j.append("researcher", "checkpoint_submitted", ck, note=req.get("note", ""))
        self.j.event(f"{ck} submitted as final candidate", checkpoint=ck)

    def req_validate(self, name, req, state):
        p = self.c.workspace / req.get("path", "")
        if not p.exists() or not p.resolve().is_relative_to(self.c.workspace.resolve()):
            return self.reject(name, "path must be a file inside the research workspace")
        scan = (
            self.scan_dir(p)
            if p.is_dir()
            else self.decon.scan_rows(p.read_text(errors="ignore").splitlines())
        )
        out = {"rows": scan["rows"], "contaminated_rows": scan["contaminated_rows"]}
        self.j.append("environment", "decontamination", None, stage="validate", path=str(p), **out)
        self.j.event(
            f"validate {req.get('path')}: {out['contaminated_rows']} of {out['rows']} "
            f"rows match benchmark items",
            **out,
        )

    # ---------- 2. updates
    def collect_updates(self) -> None:
        state = load_state(self.c.record)
        for w in state.active():
            kind = "job_state" if w["id"].startswith("job") else "eval_state"
            st = self.ex.poll(w["run_id"])
            if st["state"] == "UNKNOWN":
                continue
            if st["state"] != w["state"]:
                if st["state"] == "SUCCESS":
                    self.on_success(w, st)
                else:
                    if st["state"] in TERMINAL:  # keep logs of failed runs for the researcher
                        logdir = self.c.record / "logs"
                        logdir.mkdir(parents=True, exist_ok=True)
                        try:
                            text = self.ex.logs(w["run_id"], 300)
                        except Exception as e:  # never let log capture block state updates
                            text = f"log capture failed: {e!r}"
                        (logdir / f"{w['id']}.log").write_text(text)
                        st = {
                            **st,
                            "log_tail": text.strip().splitlines()[-1][:300] if text.strip() else "",
                        }
                    self.j.append("environment", kind, w["id"], **st)
                    if st["state"] in TERMINAL:
                        self.j.event(f"{w['id']} {st['state']}", id=w["id"], **st)

    def on_success(self, w: dict, st: dict) -> None:
        if w["id"].startswith("job"):
            ck = f"ckpt-{w['id']}"
            local = self.c.record / "checkpoints" / ck
            self.ex.fetch(w["id"], local)
            scan = (
                self.decon.scan_rows((local / "train_data.jsonl").read_text().splitlines())
                if (local / "train_data.jsonl").exists()
                else {"rows": 0, "contaminated_rows": 0, "missing": True}
            )
            self.j.append("environment", "decontamination", w["id"], stage="post-job", **scan)
            metrics = (
                json.loads((local / "metrics.json").read_text())
                if (local / "metrics.json").exists()
                else {}
            )
            has_adapter = (local / "adapter" / "adapter_config.json").exists()
            if not has_adapter:
                self.j.append(
                    "environment",
                    "job_state",
                    w["id"],
                    **{**st, "state": "FAILED"},
                    reason="job exited 0 but wrote no adapter/",
                )
                self.j.event(f"{w['id']} FAILED: no adapter/ in output", id=w["id"])
                return
            acfg = json.loads((local / "adapter" / "adapter_config.json").read_text())
            self.j.append("environment", "job_state", w["id"], **st)
            self.j.append(
                "environment",
                "checkpoint_registered",
                ck,
                job=w["id"],
                parents=[w["parent"]],
                commit=w["commit"],
                recipe=w.get("recipe"),
                command=w["command"],
                remote=self.ex.persist_dir(w["id"]),
                base_model=self.c.cfg["model"]["name"],
                base_revision=self.c.cfg["model"]["revision"],
                adapter_config={
                    k: acfg.get(k) for k in ("r", "lora_alpha", "lora_dropout", "target_modules")
                },
                metrics=metrics,
                kind="lora",
            )
            if scan.get("contaminated_rows"):
                self.j.append(
                    "environment",
                    "checkpoint_flagged",
                    ck,
                    reason="contaminated",
                    contaminated_rows=scan["contaminated_rows"],
                )
            self.j.event(f"{w['id']} SUCCESS -> {ck}", id=w["id"], checkpoint=ck)
            if w.get("eval_after"):
                state = load_state(self.c.record)
                eid = self.next_id("eval", state)
                self.j.append(
                    "environment",
                    "eval_queued",
                    eid,
                    checkpoint=ck,
                    suite="dev",
                    max_minutes=self.c.budget["max_eval_minutes"],
                )
                self.j.event(f"{eid} queued for {ck}", eval=eid, checkpoint=ck)
        else:
            sealed = w.get("suite") == "heldout"
            local = (self.c.root / "heldout_results" if sealed else self.c.record / "results") / w[
                "id"
            ]
            self.ex.fetch(w["id"], local)
            summ = json.loads((local / "summary.json").read_text())
            self.j.append(
                "environment",
                "eval_state",
                w["id"],
                **st,
                accuracy=summ["overall"]["accuracy"],
                ci95=summ["overall"]["ci95"],
            )
            self.j.event(
                f"{w['id']} SUCCESS: {w['checkpoint']} {w.get('suite', 'dev')} accuracy "
                f"{summ['overall']['accuracy']:.3f}",
                id=w["id"],
                checkpoint=w["checkpoint"],
                accuracy=summ["overall"]["accuracy"],
            )

    def enforce_runtime(self) -> None:
        state = load_state(self.c.record)
        from .config import iso_to_epoch

        for w in state.active():
            if (
                w.get("submitted_ts")
                and time.time() - iso_to_epoch(w["submitted_ts"]) > (w["max_minutes"] + 10) * 60
            ):
                self.ex.cancel(w["run_id"])
                self.j.append("environment", "cancel_requested", w["id"], reason="over runtime")

    # ---------- 3. launch
    def cancel_queued_if_closed(self) -> None:
        state = load_state(self.c.record)
        if state.campaign.get("status") != "closed":
            return
        for w in state.queue():
            if not w.get("operator"):
                kind = "job_state" if w["id"].startswith("job") else "eval_state"
                self.j.append(
                    "environment",
                    kind,
                    w["id"],
                    state="CANCELED",
                    reason="campaign closed before it could run",
                )
                self.j.event(f"{w['id']} CANCELED (campaign closed)", id=w["id"])

    def launch_ready(self) -> None:
        state = load_state(self.c.record)
        q = state.queue()
        if not q:
            return
        w = q[0]
        ok, why = can_launch(
            self.c,
            state,
            w["max_minutes"],
            operator=bool(w.get("operator")),
            kind="job" if w["id"].startswith("job") else "eval",
        )
        if not ok:
            # 2) tell everyone once why the queue is not moving
            if why != "a GPU job is already running" and w.get("blocked") != why:
                kind = "job_state" if w["id"].startswith("job") else "eval_state"
                self.j.append("environment", kind, w["id"], state="QUEUED", blocked=why)
                self.j.event(f"{w['id']} waiting: {why}", id=w["id"])
            return
        is_job = w["id"].startswith("job")
        kind = "job_state" if is_job else "eval_state"
        self.j.append("environment", "launching", w["id"])  # journal first
        try:
            if is_job:
                code = self.c.root / "snapshots" / w["id"]
                parent = state.checkpoints[w["parent"]]
                env = {
                    "MA_RECIPE": w.get("recipe") or "",
                    "MA_JOB_ID": w["id"],
                    "MA_BASE_MODEL": self.c.cfg["model"]["name"],
                    "MA_BASE_REVISION": self.c.cfg["model"].get("revision") or "",
                    "MA_PARENT_ADAPTER": ""
                    if w["parent"] == "base"
                    else parent["remote"] + "/adapter",
                    "MA_DATA_DIR": self.c.cfg["data_pool_remote"],
                    "MA_MODEL_DIR": self.c.cfg["model"].get("workspace_dir") or "",
                }
                run_id = self.ex.submit(w["id"], code, w["command"], env, w["max_minutes"])
            else:
                code = self.c.root / "eval_snapshots" / w["id"]
                snapshot(
                    Path(self.c.cfg["evaluator"]["repo"]), self.c.cfg["evaluator"]["commit"], code
                )
                suite = w.get("suite", "dev")
                shutil.copy(self.c.root / self.c.cfg["suites"][suite], code / "suite.jsonl")
                ck = state.checkpoints[w["checkpoint"]]
                adapter = "" if w["checkpoint"] == "base" else ck["remote"] + "/adapter"
                m, ecfg = self.c.cfg["model"], self.c.cfg["evaluator"]
                cached = m.get("workspace_dir")
                base = '"$MA_BASE_MODEL"' if cached else m["name"]
                cmd = (
                    'python jobs/eval_entry.py --suite suite.jsonl --out "$MA_OUTPUT" '
                    f"--base {base} --max-new-tokens {ecfg.get('max_new_tokens', 512)}"
                    + (f" --revision {m['revision']}" if m.get("revision") and not cached else "")
                    + (f" --adapter {adapter}" if adapter else "")
                )
                run_id = self.ex.submit(
                    w["id"],
                    code,
                    cmd,
                    {"MA_JOB_ID": w["id"], "MA_MODEL_DIR": cached or ""},
                    w["max_minutes"],
                )
        except Exception as e:  # submission failure is recorded, never silent
            self.j.append("environment", kind, w["id"], state="ERROR", error=str(e)[-800:])
            self.j.event(f"{w['id']} ERROR at submit: {str(e)[-200:]}", id=w["id"])
            return
        self.j.append(
            "environment",
            kind,
            w["id"],
            state="SUBMITTED",
            run_id=run_id,
            submitted_ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.j.event(f"{w['id']} submitted", id=w["id"], run_id=run_id)

    # ---------- loop
    def tick(self) -> None:
        self.process_requests()
        self.collect_updates()
        self.enforce_runtime()
        self.cancel_queued_if_closed()
        self.launch_ready()

    def sync_record(self) -> None:
        r = self.c.record
        if not (r / ".git").exists():
            return
        subprocess.run(["git", "add", "-A"], cwd=r, capture_output=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=r).returncode:
            subprocess.run(
                ["git", "commit", "-q", "-m", "record update"], cwd=r, capture_output=True
            )
            subprocess.run(["git", "push", "-q"], cwd=r, capture_output=True)

    def run(self, interval: int = 60, once: bool = False) -> None:
        self.j.append("environment", "controller_start", None, interval=interval)
        while True:
            try:
                self.tick()
            except Exception as e:  # keep the loop alive; record the failure
                self.j.append("environment", "controller_error", None, error=repr(e)[-800:])
            self.sync_record()
            st = load_state(self.c.record)
            if once or st.campaign.get("status") == "closed" and not st.active() and not st.queue():
                return
            time.sleep(interval)


def write_budget_snapshot(c: Campaign) -> dict:
    return budget_report(c, load_state(c.record))


def campaign_config_template() -> str:
    return yaml.safe_dump(
        {
            "name": "campaign-001",
            "goal": (
                "Maximize mathematical reasoning performance of Qwen2.5-0.5B (base) on the "
                "development suite within the allocated research budget."
            ),
            "model": {
                "name": "Qwen/Qwen2.5-0.5B",
                "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
            },
            "budget": {
                "max_campaign_hours": 6,
                "max_training_jobs": 10,
                "max_concurrent_gpu_jobs": 1,
                "max_job_runtime_minutes": 60,
                "max_gpu_hours": 6,
                "max_eval_minutes": 30,
            },
            "suites": {"dev": "suites/dev.jsonl", "heldout": "heldout/heldout.jsonl"},
            "evaluator": {"repo": "<path to mini-athanor repo>", "commit": "<pinned commit>"},
            "research_workspace": "<path to researcher workspace git repo>",
            "data_pool_remote": "<path the jobs read the data pool from>",
            "executor": {
                "kind": "air",
                "profile": "<operator profile>",
                "persist_root": "/Workspace/Users/<operator>/mini-athanor/<campaign>",
            },
        },
        sort_keys=False,
    )
