"""CPU end-to-end campaign with the LocalExecutor: real starter training (tiny random model),
real frozen evaluator, lineage, budget and contamination rejections, controller restart."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from miniathanor.cli import main as cli
from miniathanor.controller import Controller
from miniathanor.record import TERMINAL, Journal, load_state

REPO = Path(__file__).resolve().parents[1]
TOK = ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987")
Q1 = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in "
    "May. How many clips did Natalia sell altogether in April and May?"
)


def sh(*a, cwd=None):
    subprocess.run(a, cwd=cwd, check=True, capture_output=True)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    try:
        from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

        tok = AutoTokenizer.from_pretrained(TOK[0], revision=TOK[1])
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")
    import torch

    torch.manual_seed(0)
    d = tmp_path_factory.mktemp("tiny")
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=2048,
    )
    Qwen2ForCausalLM(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return d


def make_suites(d: Path):
    (d / "pool").mkdir(parents=True)
    dev = [
        {"id": "gsm8k-test-0000", "source": "gsm8k", "question": Q1, "answer": "72"},
        {
            "id": "gsm8k-test-0001",
            "source": "gsm8k",
            "question": "What is 2 times 3?",
            "answer": "6",
        },
        {
            "id": "dev-syn-2-00000",
            "source": "synthetic",
            "question": "What is 12 + 34?",
            "answer": "46",
            "a": 12,
            "b": 34,
            "digits": 2,
        },
    ]
    held = [
        {
            "id": "gsm8k-test-0002",
            "source": "gsm8k",
            "question": "What is 5 plus 5?",
            "answer": "10",
        }
    ]
    pool = [
        {
            "id": f"tr-{i}",
            "source": "gsm8k",
            "question": f"What is {i} plus {i}?",
            "answer": str(2 * i),
            "solution": f"{i}+{i}={2 * i}\n#### {2 * i}",
        }
        for i in range(50, 70)
    ]
    pool.append({"id": "leak", "source": "gsm8k", "question": Q1, "solution": "#### 72"})
    for name, rows in (
        ("dev.jsonl", dev),
        ("heldout.jsonl", held),
        ("pool/gsm8k_train_v1.jsonl", pool),
    ):
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


def frozen_repo(dst: Path) -> Path:
    shutil.copytree(REPO / "src", dst / "src")
    shutil.copytree(REPO / "jobs", dst / "jobs")
    sh("git", "init", "-q", "-b", "main", cwd=dst)
    sh("git", "add", "-A", cwd=dst)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "frozen", cwd=dst)
    return dst


def run_until(ctl: Controller, cond, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        ctl.tick()
        st = load_state(ctl.c.record)
        if cond(st):
            return st
        time.sleep(1)
    raise AssertionError(
        "timeout; journal tail: " + json.dumps(Journal(ctl.c.record).entries()[-6:], indent=1)
    )


def test_campaign_end_to_end(tmp_path, tiny_model, capsys, monkeypatch):
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    make_suites(tmp_path / "suites_src")
    ev = frozen_repo(tmp_path / "evaluator")
    camp, ws = tmp_path / "camp", tmp_path / "ws"
    (tmp_path / "budget.yaml").write_text(
        yaml.safe_dump({"max_training_jobs": 2, "max_job_runtime_minutes": 10})
    )
    cli(
        [
            "campaign",
            "init",
            "--dir",
            str(camp),
            "--name",
            "t",
            "--workspace",
            str(ws),
            "--evaluator-repo",
            str(ev),
            "--executor",
            "local",
            "--suites-from",
            str(tmp_path / "suites_src"),
            "--budget",
            str(tmp_path / "budget.yaml"),
        ]
    )
    cfg = yaml.safe_load((camp / "config.yaml").read_text())
    cfg["model"] = {"name": str(tiny_model), "revision": None}
    cfg["evaluator"]["max_new_tokens"] = 8
    (camp / "config.yaml").write_text(yaml.safe_dump(cfg))
    init = Journal(camp / "record").entries()[0]["data"]
    assert init["data_pool"]["gsm8k_train_v1"]["removed_contaminated"] == 1  # 'leak' row
    assert oct((camp / "heldout").stat().st_mode)[-3:] == "700"

    # researcher writes a tiny recipe and commits it
    (ws / "recipes" / "tiny.yaml").write_text(
        yaml.safe_dump(
            {
                "seed": 0,
                "training": {
                    "learning_rate": 1e-3,
                    "batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "max_steps": 2,
                    "max_seq_length": 256,
                },
                "lora": {"rank": 4, "alpha": 8, "dropout": 0.0},
                "data": {"dataset": "gsm8k_train_v1"},
            }
        )
    )
    sh("git", "add", "-A", cwd=ws)
    sh("git", "-c", "user.name=r", "-c", "user.email=r@r", "commit", "-q", "-m", "tiny", cwd=ws)
    env = ["--campaign", str(camp)]

    # not open yet -> rejected
    cli(env + ["job", "start", "--recipe", "recipes/tiny.yaml"])
    ctl = Controller(camp)
    ctl.tick()
    assert load_state(camp / "record").rejected[-1]["reason"] == "campaign is not open"

    cli(env + ["campaign", "start"])
    cli(env + ["job", "start", "--recipe", "recipes/tiny.yaml", "--note", "first"])
    st = run_until(ctl, lambda s: any(e["state"] in TERMINAL for e in s.evals.values()))
    e1 = next(iter(st.evals.values()))
    assert st.jobs["job-001"]["state"] == "SUCCESS", st.jobs
    assert e1["state"] == "SUCCESS" and e1["checkpoint"] == "ckpt-job-001"
    ck = st.checkpoints["ckpt-job-001"]
    assert ck["parents"] == ["base"] and ck["adapter_config"]["r"] == 4 and len(ck["commit"]) == 40
    items = [
        json.loads(x)
        for x in (camp / "record" / "results" / e1["id"] / "items.jsonl").read_text().splitlines()
    ]
    assert len(items) == 3 and {
        "response",
        "reference",
        "truncated",
        "repetition_loop",
        "invalid_format",
        "n_new_tokens",
    } <= set(items[0])
    assert any("step_verdict" in i for i in items)

    # journal order for job-001: request -> decontamination -> queued -> launching -> SUBMITTED
    ent = Journal(camp / "record").entries()
    kinds = [
        (x["kind"], x["data"].get("state"))
        for x in ent
        if x["id"] in ("job-001", None)
        and x["kind"] in ("request", "job_queued", "launching", "job_state")
    ]
    first = [k for k in kinds if k[0] != "request"]
    assert first[:2] == [("job_queued", None), ("launching", None)]
    assert first[2] == ("job_state", "SUBMITTED")

    # continued training from ckpt-job-001 (lineage), with a fresh controller (restart)
    cli(
        env
        + ["job", "start", "--recipe", "recipes/tiny.yaml", "--parent", "ckpt-job-001", "--no-eval"]
    )
    ctl = Controller(camp)
    st = run_until(ctl, lambda s: s.jobs.get("job-002", {}).get("state") in TERMINAL)
    assert st.jobs["job-002"]["state"] == "SUCCESS"
    assert [c["id"] for c in st.lineage("ckpt-job-002")] == ["ckpt-job-002", "ckpt-job-001", "base"]

    # job limit (2) reached -> rejected
    cli(env + ["job", "start", "--recipe", "recipes/tiny.yaml"])
    ctl.tick()
    assert "limit" in load_state(camp / "record").rejected[-1]["reason"]

    # contaminated snapshot is rejected before any job runs (raise the limit first)
    cfg = yaml.safe_load((camp / "config.yaml").read_text())
    cfg["budget"]["max_training_jobs"] = 5
    (camp / "config.yaml").write_text(yaml.safe_dump(cfg))
    (ws / "data.jsonl").write_text(json.dumps({"question": Q1, "solution": "#### 72"}) + "\n")
    sh("git", "add", "-A", cwd=ws)
    sh("git", "-c", "user.name=r", "-c", "user.email=r@r", "commit", "-q", "-m", "leak", cwd=ws)
    cli(env + ["job", "start", "--recipe", "recipes/tiny.yaml"])
    Controller(camp).tick()
    r = load_state(camp / "record").rejected[-1]
    assert r["reason"].startswith("code snapshot contains") and r["contaminated_rows"] == 1

    # researcher views
    capsys.readouterr()
    cli(env + ["--json", "leaderboard"])
    lb = json.loads(capsys.readouterr().out)
    assert lb[0]["checkpoint"] == "ckpt-job-001"
    cli(env + ["--json", "campaign", "resume"])
    res = json.loads(capsys.readouterr().out)
    assert res["status"] == "open" and res["budget"]["training_jobs_used"] == 2
    cli(env + ["checkpoint", "submit", "--id", "ckpt-job-001"])
    Controller(camp).tick()
    assert load_state(camp / "record").submitted == "ckpt-job-001"

    # operator: close the campaign, then the sealed held-out evaluation
    cli(env + ["campaign", "stop"])
    cli(env + ["eval", "heldout", "--checkpoint", "ckpt-job-001"])
    st = run_until(
        Controller(camp),
        lambda s: any(
            e.get("suite") == "heldout" and e["state"] in TERMINAL for e in s.evals.values()
        ),
    )
    he = [e for e in st.evals.values() if e.get("suite") == "heldout"][0]
    assert he["state"] == "SUCCESS"
    assert (camp / "heldout_results" / he["id"] / "summary.json").exists()
    assert not (camp / "record" / "results" / he["id"]).exists()
    capsys.readouterr()
    cli(env + ["--json", "leaderboard"])
    assert all(r["eval"] != he["id"] for r in json.loads(capsys.readouterr().out))


def _chunk_model(src: Path, dst: Path, corrupt: bool = False) -> None:
    import hashlib

    (dst / "chunks").mkdir(parents=True)
    for f in src.iterdir():
        if f.suffix in (".json", ".txt"):
            shutil.copy(f, dst / f.name)
    data = (src / "model.safetensors").read_bytes()
    half = len(data) // 2
    (dst / "chunks" / "part-000").write_bytes(data[:half])
    (dst / "chunks" / "part-001").write_bytes(data[half:] if not corrupt else data[half:] + b"x")
    (dst / "model.safetensors.sha256").write_text(hashlib.sha256(data).hexdigest() + "\n")


@pytest.mark.parametrize("corrupt", [False, True])
def test_chunked_model_cache(tmp_path, tiny_model, monkeypatch, corrupt):
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    make_suites(tmp_path / "suites_src")
    ev = frozen_repo(tmp_path / "evaluator")
    camp, ws = tmp_path / "camp", tmp_path / "ws"
    cli(
        [
            "campaign",
            "init",
            "--dir",
            str(camp),
            "--name",
            "c",
            "--workspace",
            str(ws),
            "--evaluator-repo",
            str(ev),
            "--executor",
            "local",
            "--suites-from",
            str(tmp_path / "suites_src"),
        ]
    )
    _chunk_model(Path(tiny_model), tmp_path / "cache", corrupt)
    cfg = yaml.safe_load((camp / "config.yaml").read_text())
    cfg["model"] = {
        "name": "unused-when-cached",
        "revision": None,
        "workspace_dir": str(tmp_path / "cache"),
    }
    cfg["evaluator"]["max_new_tokens"] = 8
    (camp / "config.yaml").write_text(yaml.safe_dump(cfg))
    (ws / "recipes" / "tiny.yaml").write_text(
        yaml.safe_dump(
            {
                "training": {
                    "learning_rate": 1e-3,
                    "batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "max_steps": 1,
                    "max_seq_length": 256,
                },
                "lora": {"rank": 4, "alpha": 8},
                "data": {"dataset": "gsm8k_train_v1"},
            }
        )
    )
    sh("git", "add", "-A", cwd=ws)
    sh("git", "-c", "user.name=r", "-c", "user.email=r@r", "commit", "-q", "-m", "t", cwd=ws)
    env = ["--campaign", str(camp)]
    cli(env + ["campaign", "start"])
    cli(env + ["job", "start", "--recipe", "recipes/tiny.yaml"])
    ctl = Controller(camp)
    if corrupt:
        st = run_until(ctl, lambda s: s.jobs.get("job-001", {}).get("state") in TERMINAL)
        assert st.jobs["job-001"]["state"] == "FAILED"
        log = (camp / "local_executor" / "runs" / "job-001" / "log").read_text()
        assert "sha256 mismatch" in log
    else:
        st = run_until(ctl, lambda s: any(e["state"] in TERMINAL for e in s.evals.values()))
        assert st.jobs["job-001"]["state"] == "SUCCESS"
        assert next(iter(st.evals.values()))["state"] == "SUCCESS"
