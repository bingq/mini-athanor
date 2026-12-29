"""`miniathanor` command line. Researcher commands read the record and write request files;
they never call Databricks. Operator commands manage the campaign and run the controller.

The campaign directory comes from --campaign or $MINIATHANOR_CAMPAIGN. Every command prints
JSON (indented by default, one line with --json).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import yaml

from . import datasets
from .config import Campaign, budget_report
from .record import TERMINAL, Journal, load_state


def out(obj, compact: bool) -> None:
    print(json.dumps(obj, indent=None if compact else 2, default=str))


def request(c: Campaign, payload: dict) -> dict:
    """Write one request file. The controller journals it before acting on it."""
    c.requests.mkdir(parents=True, exist_ok=True)
    name = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}.json"
    tmp = c.requests / f".{name}.tmp"
    tmp.write_text(json.dumps(payload))
    tmp.rename(c.requests / name)
    return {"request_file": name, "status": "submitted to the environment; watch `events`"}


def leaderboard(state) -> list[dict]:
    rows = [
        {
            "eval": e["id"],
            "checkpoint": e["checkpoint"],
            "accuracy": e.get("accuracy"),
            "ci95": e.get("ci95"),
        }
        for e in state.evals.values()
        if e["state"] == "SUCCESS" and e.get("suite", "dev") == "dev"
    ]
    return sorted(rows, key=lambda r: -(r["accuracy"] or 0))


# ---------------- operator: campaign init ----------------
def campaign_init(a) -> dict:
    root = Path(a.dir).resolve()
    if (root / "config.yaml").exists():
        raise SystemExit(f"{root} already has a campaign")
    repo = Path(a.evaluator_repo).resolve()
    if subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True
    ).stdout.strip():
        raise SystemExit("evaluator repo has uncommitted changes; commit before pinning")
    for sub in (
        "record/results",
        "record/checkpoints",
        "requests",
        "suites",
        "heldout",
        "data_pool",
        "snapshots",
        "eval_snapshots",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)
    os.chmod(root / "heldout", 0o700)
    # closed by default: nothing is readable by other users until the operator applies
    # infra/researcher_access.sh (which opens record/, data_pool/ and requests/ to group mar)
    os.chmod(root, 0o750)
    for d in ("suites", "snapshots", "eval_snapshots"):
        os.chmod(root / d, 0o700)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True
    ).stdout.strip()
    if a.suites_from:  # tests / reuse: copy prepared suites
        src = Path(a.suites_from)
        dev, held = (
            datasets.read_jsonl(src / "dev.jsonl"),
            datasets.read_jsonl(src / "heldout.jsonl"),
        )
        pool = {p.stem: datasets.read_jsonl(p) for p in (src / "pool").glob("*.jsonl")}
    else:
        s = datasets.build_suites(a.seed_split, a.seed_dev, a.seed_heldout)
        dev, held = s["dev"], s["heldout"]
        excl = datasets.pair_keys(dev + held)
        pool = {
            "gsm8k_train_v1": datasets.gsm8k_rows("train"),
            "synthetic_add_train_v1": datasets.synthetic(
                5000, [2, 3, 4, 5, 6, 7], a.seed_train, "train-syn", excl, with_solution=True
            ),
        }
    dev_sha = datasets.write_jsonl(dev, root / "suites" / "dev.jsonl")
    held_sha = datasets.write_jsonl(held, root / "heldout" / "heldout.jsonl")
    os.chmod(root / "heldout" / "heldout.jsonl", 0o600)
    deco = datasets.Decontaminator(dev + held)
    pool_meta = {}
    for name, rows in pool.items():
        texts = [r["question"] + " " + r.get("solution", "") for r in rows]
        scan = deco.scan_rows(texts)
        bad = set(i for i, t in enumerate(texts) if deco.match(t))
        clean = [r for i, r in enumerate(rows) if i not in bad]
        sha = datasets.write_jsonl(clean, root / "data_pool" / f"{name}.jsonl")
        pool_meta[name] = {
            "rows": len(clean),
            "removed_contaminated": len(bad),
            "sha256": sha,
            "scanned": scan["rows"],
        }
    cfg = yaml.safe_load(
        __import__("miniathanor.controller", fromlist=["x"]).campaign_config_template()
    )
    cfg.update(
        name=a.name,
        research_workspace=str(Path(a.workspace).resolve()),
        evaluator={"repo": str(repo), "commit": commit},
        data_pool_remote=a.data_pool_remote or str(root / "data_pool"),
    )
    if a.executor == "local":
        cfg["executor"] = {"kind": "local", "root": str(root / "local_executor")}
    else:
        cfg["executor"] = {
            "kind": "air",
            "profile": a.profile,
            "persist_root": a.persist_root,
            "experiment_prefix": f"ma-{a.name}",
        }
    if a.budget:
        cfg["budget"].update(yaml.safe_load(Path(a.budget).read_text()))
    (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    j = Journal(root / "record")
    j.append(
        "operator",
        "campaign_init",
        None,
        name=a.name,
        goal=cfg["goal"],
        model=cfg["model"],
        budget=cfg["budget"],
        evaluator_commit=commit,
        dev_suite_sha256=dev_sha,
        dev_items=len(dev),
        heldout_sha256=held_sha,
        data_pool=pool_meta,
    )
    j.append(
        "operator",
        "base_checkpoint",
        "base",
        base_model=cfg["model"]["name"],
        base_revision=cfg["model"]["revision"],
        kind="base",
    )
    ws = Path(a.workspace)
    if not (ws / "starter").exists():
        ws.mkdir(parents=True, exist_ok=True)
        repo_root = Path(__file__).resolve().parents[2]
        shutil.copytree(repo_root / "starter", ws / "starter")
        shutil.copytree(repo_root / "recipes", ws / "recipes", dirs_exist_ok=True)
        shutil.copy(repo_root / "starter" / "RESEARCHER.md", ws / "CLAUDE.md")
        (ws / "notes.md").write_text("# Research notes\n")
        if not (ws / ".git").exists():
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=ws, check=True)
        subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=researcher",
                "-c",
                "user.email=researcher@localhost",
                "commit",
                "-q",
                "-m",
                "starter code",
            ],
            cwd=ws,
            check=True,
        )
    return {
        "campaign": str(root),
        "evaluator_commit": commit,
        "dev_items": len(dev),
        "heldout_items": len(held),
        "data_pool": pool_meta,
    }


# ---------------- main ----------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="miniathanor")
    ap.add_argument("--campaign", default=os.environ.get("MINIATHANOR_CAMPAIGN"))
    ap.add_argument("--json", action="store_true", help="compact one-line JSON")
    sub = ap.add_subparsers(dest="noun", required=True)

    def noun(name):
        p = sub.add_parser(name)
        return p.add_subparsers(dest="verb", required=True)

    camp = noun("campaign")
    ci = camp.add_parser("init")
    ci.add_argument("--dir", required=True)
    ci.add_argument("--name", required=True)
    ci.add_argument("--workspace", required=True)
    ci.add_argument("--evaluator-repo", default=str(Path(__file__).resolve().parents[2]))
    ci.add_argument("--executor", choices=["local", "air"], default="air")
    ci.add_argument("--profile")
    ci.add_argument("--persist-root")
    ci.add_argument("--data-pool-remote")
    ci.add_argument("--budget", help="YAML file with budget overrides")
    ci.add_argument("--suites-from")
    ci.add_argument("--seed-split", type=int, default=20261229)
    ci.add_argument("--seed-dev", type=int, default=101)
    ci.add_argument("--seed-heldout", type=int, default=202)
    ci.add_argument("--seed-train", type=int, default=303)
    for v in ("status", "resume", "start", "stop"):
        camp.add_parser(v)

    job = noun("job")
    js = job.add_parser("start")
    js.add_argument("--recipe")
    js.add_argument("--command", help="custom program, run from the workspace snapshot root")
    js.add_argument("--parent", default="base")
    js.add_argument("--commit", default="HEAD")
    js.add_argument("--no-eval", action="store_true")
    js.add_argument("--max-minutes", type=int)
    js.add_argument("--note", default="")
    for v in ("status", "logs", "wait", "stop"):
        p = job.add_parser(v)
        p.add_argument("--id", required=True)
        if v == "wait":
            p.add_argument("--timeout", type=int, default=7200)

    ev = noun("eval")
    p = ev.add_parser("start")
    p.add_argument("--checkpoint", required=True)
    for v in ("status", "results"):
        p = ev.add_parser(v)
        p.add_argument("--id", required=True)
    p = ev.add_parser("heldout", help="operator only, after the campaign")
    p.add_argument("--checkpoint", required=True)

    dt = noun("data")
    dt.add_parser("list")
    p = dt.add_parser("inspect")
    p.add_argument("--id", required=True)
    p.add_argument("--n", type=int, default=3)
    p = dt.add_parser("validate")
    p.add_argument("--path", required=True, help="file inside the research workspace")

    ck = noun("checkpoint")
    ck.add_parser("list")
    for v in ("inspect", "lineage", "submit"):
        p = ck.add_parser(v)
        p.add_argument("--id", required=True)

    for v in ("history", "leaderboard", "notes", "budget", "events"):
        p = sub.add_parser(v)
        if v == "history":
            p.add_argument("--n", type=int, default=30)
        if v == "events":
            p.add_argument("--follow", action="store_true")
    ctl = noun("controller")
    p = ctl.add_parser("run")
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--once", action="store_true")

    a = ap.parse_args(argv)
    cj = a.json

    if a.noun == "campaign" and a.verb == "init":
        return out(campaign_init(a), cj)
    if not a.campaign:
        raise SystemExit("set --campaign or MINIATHANOR_CAMPAIGN")
    c = Campaign.load(Path(a.campaign))
    j = Journal(c.record)
    st = load_state(c.record)

    if a.noun == "campaign":
        if a.verb in ("start", "stop"):
            j.append("operator", f"campaign_{a.verb}", None)
            j.event(f"campaign {a.verb}")
            return out(
                {"campaign": c.cfg["name"], "status": "open" if a.verb == "start" else "closed"}, cj
            )
        res = {
            "campaign": c.cfg["name"],
            "status": st.campaign.get("status"),
            "goal": st.campaign.get("goal"),
            "budget": budget_report(c, st),
            "queue": [w["id"] for w in st.queue()],
            "active": [w["id"] for w in st.active()],
            "leaderboard": leaderboard(st)[:5],
            "submitted": st.submitted,
            "rejected_requests": st.rejected[-5:],
            "jobs": {k: v["state"] for k, v in st.jobs.items()},
            "evals": {k: v["state"] for k, v in st.evals.items()},
            "checkpoints": sorted(st.checkpoints),
            "notes": str(c.workspace / "notes.md"),
        }
        refs = [e["data"] for e in j.entries() if e["kind"] == "reference_scores"]
        if refs:
            res["reference_scores"] = refs[-1]
        if a.verb == "resume":
            res["last_events"] = (
                (c.record / "events.jsonl").read_text().splitlines()[-15:]
                if (c.record / "events.jsonl").exists()
                else []
            )
            res["hint"] = "Arm a Monitor on `miniathanor events --follow` to get job events."
        return out(res, cj)

    if a.noun == "job":
        if a.verb == "start":
            if not (a.recipe or a.command):
                raise SystemExit("give --recipe or --command")
            return out(
                request(
                    c,
                    {
                        "type": "job",
                        "recipe": a.recipe,
                        "command": a.command,
                        "parent_checkpoint": a.parent,
                        "commit": a.commit,
                        "eval_after": not a.no_eval,
                        "max_minutes": a.max_minutes or c.budget["max_job_runtime_minutes"],
                        "note": a.note,
                    },
                ),
                cj,
            )
        if a.id not in st.jobs:
            raise SystemExit(f"unknown job {a.id}")
        if a.verb == "status":
            return out(st.jobs[a.id], cj)
        if a.verb == "stop":
            return out(request(c, {"type": "stop", "id": a.id}), cj)
        if a.verb == "logs":
            for p in (
                c.record / "checkpoints" / f"ckpt-{a.id}" / "stdout.log",
                c.record / "logs" / f"{a.id}.log",
            ):
                if p.exists():
                    return print(p.read_text()[-20000:])
            return out({"logs": "not available yet; they are copied when the job finishes"}, cj)
        if a.verb == "wait":
            t0 = time.time()
            while load_state(c.record).jobs[a.id]["state"] not in TERMINAL:
                if time.time() - t0 > a.timeout:
                    return out({"id": a.id, "state": "still running (timeout)"}, cj)
                time.sleep(15)
            return out(load_state(c.record).jobs[a.id], cj)

    if a.noun == "eval":
        if a.verb == "start":
            return out(request(c, {"type": "eval", "checkpoint": a.checkpoint}), cj)
        if a.verb == "heldout":  # operator only: the researcher cannot write the journal
            if a.checkpoint not in st.checkpoints:
                raise SystemExit(f"unknown checkpoint {a.checkpoint}")
            eid = f"eval-{len(st.evals) + 1:03d}"
            j.append(
                "operator",
                "eval_queued",
                eid,
                checkpoint=a.checkpoint,
                suite="heldout",
                operator=True,
                max_minutes=c.budget["max_eval_minutes"],
            )
            return out({"queued": eid, "checkpoint": a.checkpoint, "suite": "heldout"}, cj)
        if a.id not in st.evals:
            raise SystemExit(f"unknown eval {a.id}")
        if a.verb == "status":
            return out(st.evals[a.id], cj)
        d = c.record / "results" / a.id
        if not (d / "summary.json").exists():
            return out({"id": a.id, "state": st.evals[a.id]["state"], "results": "not ready"}, cj)
        return out(
            {
                "summary": json.loads((d / "summary.json").read_text()),
                "items_file": str(d / "items.jsonl"),
            },
            cj,
        )

    if a.noun == "data":
        meta = st.campaign.get("data_pool", {})
        if a.verb == "list":
            return out(
                {
                    "data_pool_dir": str(c.root / "data_pool"),
                    "datasets": meta,
                    "remote_dir_in_jobs": c.cfg["data_pool_remote"],
                },
                cj,
            )
        if a.verb == "inspect":
            rows = datasets.read_jsonl(c.root / "data_pool" / f"{a.id}.jsonl")
            return out(
                {
                    "id": a.id,
                    "rows": len(rows),
                    "fields": sorted(rows[0]) if rows else [],
                    "examples": rows[: a.n],
                },
                cj,
            )
        return out(request(c, {"type": "validate", "path": a.path}), cj)

    if a.noun == "checkpoint":
        if a.verb == "list":
            return out(
                {
                    k: {x: v.get(x) for x in ("job", "parents", "kind", "flags")}
                    for k, v in st.checkpoints.items()
                },
                cj,
            )
        if a.id not in st.checkpoints:
            raise SystemExit(f"unknown checkpoint {a.id}")
        if a.verb == "inspect":
            ev = [e for e in st.evals.values() if e["checkpoint"] == a.id]
            return out({**st.checkpoints[a.id], "evaluations": ev}, cj)
        if a.verb == "lineage":
            return out(
                [
                    {x: v.get(x) for x in ("id", "job", "parents", "commit", "recipe")}
                    for v in st.lineage(a.id)
                ],
                cj,
            )
        return out(request(c, {"type": "submit", "checkpoint": a.id}), cj)

    if a.noun == "history":
        return out(j.entries()[-a.n :], cj)
    if a.noun == "leaderboard":
        return out(leaderboard(st), cj)
    if a.noun == "notes":
        return out({"notes": str(c.workspace / "notes.md")}, cj)
    if a.noun == "budget":
        return out(budget_report(c, st), cj)
    if a.noun == "events":
        p = c.record / "events.jsonl"
        if not a.follow:
            return print(p.read_text() if p.exists() else "")
        pos = p.stat().st_size if p.exists() else 0
        while True:  # shell-level follow: no LLM polling
            if p.exists() and p.stat().st_size > pos:
                with open(p) as f:
                    f.seek(pos)
                    sys.stdout.write(f.read())
                    sys.stdout.flush()
                    pos = f.tell()
            time.sleep(5)
    if a.noun == "controller":
        from .controller import Controller

        return Controller(Path(a.campaign)).run(a.interval, a.once)


if __name__ == "__main__":
    main()
