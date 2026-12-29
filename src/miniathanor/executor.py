"""Executors run a job's code snapshot somewhere and report its state.

AirExecutor uses only documented `databricks air` CLI commands (run, get, cancel, logs) and
`databricks workspace export-dir`; see docs/architecture.md section 3.2.
LocalExecutor runs the same snapshot as a local process (CPU tests and dry runs).

Job contract (both executors): the command runs in the snapshot directory with environment
variables MA_* and must write its outputs to $MA_OUTPUT. The wrapper then copies $MA_OUTPUT
to the executor's durable location for that job.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import yaml

WRAPPER = """set +e
cd "${CODE_DIR}"
export PYTHONPATH="${CODE_DIR}:${CODE_DIR}/src:${PYTHONPATH:-}"
mkdir -p "$MA_OUTPUT"
rc=0
if [ -n "${MA_MODEL_DIR:-}" ]; then
  # Base model cached as 48 MB chunks (workspace files are capped at 50 MB): rebuild + verify.
  python3 - "$MA_MODEL_DIR" /tmp/ma_model <<'PY' || { echo "MODEL ASSEMBLY FAILED"; exit 3; }
import hashlib, pathlib, shutil, sys
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.is_file() and f.suffix in (".json", ".txt"):
        shutil.copy(f, dst / f.name)
h = hashlib.sha256()
with open(dst / "model.safetensors", "wb") as out:
    for part in sorted((src / "chunks").iterdir()):
        b = part.read_bytes()
        h.update(b)
        out.write(b)
want = (src / "model.safetensors.sha256").read_text().split()[0]
if h.hexdigest() != want:
    sys.exit(f"sha256 mismatch: {h.hexdigest()} != {want}")
print("model assembled and verified", want[:16])
PY
  export MA_BASE_MODEL=/tmp/ma_model MA_BASE_REVISION=""
fi
bash -c "$MA_COMMAND" > >(tee "$MA_OUTPUT/stdout.log") 2>&1 || rc=$?
echo "{\\"exit_code\\": $rc}" > "$MA_OUTPUT/exit.json"
mkdir -p "$MA_PERSIST"
cp -r "$MA_OUTPUT/." "$MA_PERSIST/" || echo "PERSIST FAILED"
echo "EXIT CODE $rc"
exit $rc
"""


class LocalExecutor:
    """Runs jobs as detached local processes. 'Remote' storage is a local directory."""

    def __init__(self, root: Path):
        self.root = Path(root)
        (self.root / "runs").mkdir(parents=True, exist_ok=True)

    def persist_dir(self, job_id: str) -> str:
        return str(self.root / "store" / job_id)

    def submit(
        self,
        job_id: str,
        code_dir: Path,
        command: str,
        env: dict,
        timeout_min: int,
        gpu: bool = True,
    ) -> str:
        run_dir = self.root / "runs" / job_id
        if (run_dir / "pid").exists():  # idempotent: same job id, same run
            return job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        e = {
            **os.environ,
            **env,
            "CODE_DIR": str(code_dir),
            "MA_COMMAND": command,
            "MA_OUTPUT": str(run_dir / "out"),
            "MA_PERSIST": self.persist_dir(job_id),
        }
        script = run_dir / "wrapper.sh"
        script.write_text(WRAPPER)
        p = subprocess.Popen(
            ["bash", "-c", f"timeout {timeout_min * 60} bash {script}; echo $? > {run_dir}/rc"],
            env=e,
            start_new_session=True,
            stdout=open(run_dir / "log", "w"),
            stderr=subprocess.STDOUT,
        )
        (run_dir / "pid").write_text(str(p.pid))
        (run_dir / "start").write_text(str(time.time()))
        return job_id

    def poll(self, run_id: str) -> dict:
        d = self.root / "runs" / run_id
        start = float((d / "start").read_text())
        if not (d / "rc").exists():
            if (d / "canceled").exists():
                return {"state": "CANCELED", "duration_seconds": round(time.time() - start)}
            return {"state": "RUNNING", "duration_seconds": None}
        rc = int((d / "rc").read_text().strip() or 1)
        dur = round((d / "rc").stat().st_mtime - start)
        if (d / "canceled").exists():
            return {"state": "CANCELED", "duration_seconds": dur}
        state = "SUCCESS" if rc == 0 else ("TIMEDOUT" if rc == 124 else "FAILED")
        return {"state": state, "duration_seconds": dur}

    def cancel(self, run_id: str) -> None:
        d = self.root / "runs" / run_id
        (d / "canceled").write_text("1")
        try:
            os.killpg(int((d / "pid").read_text()), 15)
        except (ProcessLookupError, ValueError, FileNotFoundError):
            pass

    def logs(self, run_id: str, lines: int = 200) -> str:
        p = self.root / "runs" / run_id / "log"
        return "\n".join(p.read_text().splitlines()[-lines:]) if p.exists() else ""

    def fetch(self, job_id: str, local_dir: Path) -> None:
        shutil.copytree(self.persist_dir(job_id), local_dir, dirs_exist_ok=True)


class AirExecutor:
    """Databricks AI Runtime via the `databricks air` CLI (operator's profile only)."""

    def __init__(
        self,
        profile: str,
        persist_root: str,
        accelerator: str = "GPU_1xA10",
        environment: str = "databricks_ai_v6",
        experiment_prefix: str = "mini-athanor",
    ):
        self.profile, self.persist_root = profile, persist_root.rstrip("/")
        self.accelerator, self.environment = accelerator, environment
        self.prefix = experiment_prefix

    def _cli(self, *args: str, timeout: int = 300) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["databricks", *args, "-p", self.profile],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def persist_dir(self, job_id: str) -> str:
        return f"{self.persist_root}/{job_id}"

    def job_yaml(self, job_id: str, command: str, env: dict, timeout_min: int) -> dict:
        return {
            "experiment_name": f"{self.prefix}-{job_id}",
            "compute": {"num_accelerators": 1, "accelerator_type": self.accelerator},
            "environment": {"version": self.environment},
            "code_source": {"root_path": "."},
            "timeout_minutes": int(timeout_min),
            "max_retries": 0,
            "env_variables": {
                **{k: str(v) for k, v in env.items()},
                "MA_COMMAND": command,
                "MA_OUTPUT": "/tmp/ma_out",
                "MA_PERSIST": self.persist_dir(job_id),
                "HF_HOME": "/tmp/hf",
            },
            "command": 'CODE_DIR="$CODE_SOURCE_PATH" bash "$CODE_SOURCE_PATH/.ma_wrapper.sh"',
        }

    def submit(
        self,
        job_id: str,
        code_dir: Path,
        command: str,
        env: dict,
        timeout_min: int,
        gpu: bool = True,
        dry_run: bool = False,
    ) -> str:
        (Path(code_dir) / ".ma_wrapper.sh").write_text(WRAPPER)
        yml = Path(code_dir) / ".ma_job.yaml"
        yml.write_text(yaml.safe_dump(self.job_yaml(job_id, command, env, timeout_min)))
        args = ["air", "run", "--file", str(yml), "-o", "json"]
        if dry_run:
            args.append("--dry-run")
        else:
            args += ["--idempotency-key", f"{self.prefix}-{job_id}"]
        r = self._cli(*args, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"air run failed: {r.stderr.strip()[-800:] or r.stdout[-800:]}")
        if dry_run:
            return "dry-run"
        out = r.stdout[r.stdout.index("{") :]
        return json.loads(out)["data"]["run_id"]

    def poll(self, run_id: str) -> dict:
        r = self._cli("air", "get", run_id, "-o", "json", timeout=120)
        if r.returncode != 0:
            return {"state": "UNKNOWN", "duration_seconds": None, "error": r.stderr[-300:]}
        d = json.loads(r.stdout)["data"]
        state = {
            "SUCCEEDED": "SUCCESS",
            "CANCELLED": "CANCELED",
            "TIMED_OUT": "TIMEDOUT",
            "INTERNAL_ERROR": "FAILED",
        }.get(d.get("status"), d.get("status"))
        done = state in ("SUCCESS", "FAILED", "CANCELED", "TIMEDOUT")
        return {
            "state": state,
            "duration_seconds": d.get("duration_seconds") if done else None,
            "mlflow_run_id": d.get("mlflow_run_id"),
            "dashboard_url": d.get("dashboard_url"),
        }

    def cancel(self, run_id: str) -> None:
        self._cli("air", "cancel", run_id, timeout=120)

    def logs(self, run_id: str, lines: int = 200) -> str:
        r = self._cli("air", "logs", run_id, "--tail", str(lines), timeout=180)
        return r.stdout if r.returncode == 0 else r.stderr

    def fetch(self, job_id: str, local_dir: Path) -> None:
        remote = self.persist_dir(job_id).removeprefix("/Workspace")
        r = self._cli(
            "workspace", "export-dir", remote, str(local_dir), "--overwrite", timeout=1800
        )
        if r.returncode != 0:
            raise RuntimeError(f"export-dir failed: {r.stderr[-500:]}")
