"""Launch the researcher's Claude Code session under the operator's own user (operator decision
2026-12-29), with the strongest boundary Claude Code itself provides:

- `--restricted`: ignores user/project/local settings (the operator's hooks, plugins and MCP
  servers), confines file tools to the working directories, refuses bypassPermissions.
- `--tools`: only the tools a researcher needs. `--strict-mcp-config` with no MCP servers.
- `--settings` (a file outside the workspace, read-only): permission deny rules for file tools,
  and the Bash sandbox (bubblewrap): hides credentials and sealed campaign paths from every
  command, allows writes only to the workspace and requests/, blocks the Databricks host.

Limits (documented by Claude Code): "Bash sandboxing isn't a security boundary"; the Claude Code
process itself holds the gateway credential via its credential helper; host hooks run
outside the sandbox. See docs/architecture.md section 2.

Usage:
  python infra/researcher_session.py --campaign C --workspace W [--print "prompt"] [--dry]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

HOME = Path.home()
TOOLS = "Bash,Read,Edit,Write,Glob,Grep,Monitor,WebFetch,WebSearch,TodoWrite"
SECRETS = [
    ".databrickscfg",
    ".databricks",
    ".config/gh",
    ".claude",
    ".netrc",
    ".git-credentials",
    ".ssh",
    ".aws",
]
ALLOWED_DOMAINS = [
    "huggingface.co",
    "*.huggingface.co",
    "*.hf.co",
    "pypi.org",
    "files.pythonhosted.org",
    "github.com",
    "raw.githubusercontent.com",
    "arxiv.org",
]


def settings(campaign: Path, workspace: Path) -> dict:
    sealed = [
        campaign / d
        for d in (
            "heldout",
            "heldout_results",
            "suites",
            "snapshots",
            "eval_snapshots",
            "local_executor",
        )
    ] + [campaign / "controller.log"]
    others = (
        [p for p in campaign.parent.iterdir() if p != campaign] if campaign.parent.exists() else []
    )
    secret_paths = [HOME / s for s in SECRETS]
    deny_read = [str(p) for p in sealed + others + secret_paths] + [
        "/srv/mini-athanor/proxy",
        str(HOME / "mini-athanor-campaigns"),
    ]
    deny_rules = []
    for p in sealed + others + secret_paths:
        deny_rules += [f"Read(/{p}/**)", f"Read(/{p})", f"Edit(/{p}/**)", f"Edit(/{p})"]
    for p in (
        campaign / "record",
        campaign / "config.yaml",
        campaign / "data_pool",
        HOME / "mini-athanor",
        Path("/srv/mini-athanor/env"),
    ):
        deny_rules += [f"Edit(/{p}/**)", f"Edit(/{p})"]
    return {
        "permissions": {
            "allow": [
                "Bash",
                "Read",
                "Glob",
                "Grep",
                "Monitor",
                "WebFetch",
                "WebSearch",
                "TodoWrite",
                f"Edit(/{workspace}/**)",
                f"Write(/{workspace}/**)",
            ],
            "deny": deny_rules,
            "disableBypassPermissionsMode": "disable",
        },
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "filesystem": {
                "denyRead": deny_read,
                "allowWrite": [str(workspace), str(campaign / "requests")],
            },
            "network": {"allowedDomains": ALLOWED_DOMAINS},
        },
        "env": {
            "MINIATHANOR_CAMPAIGN": str(campaign),
            "PATH": f"/srv/mini-athanor/bin:{os.environ.get('PATH', '')}",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--print", dest="prompt", default=None, help="headless one-shot prompt")
    ap.add_argument("--dry", action="store_true", help="write settings, print the command")
    ap.add_argument("--model", default=None)
    ap.add_argument("--start", default=None, help="first message of an interactive session")
    a = ap.parse_args()
    campaign, workspace = Path(a.campaign).resolve(), Path(a.workspace).resolve()
    sdir = Path("/srv/mini-athanor/researcher")
    sdir.mkdir(parents=True, exist_ok=True)
    sfile = sdir / f"{campaign.name}.settings.json"
    if sfile.exists():
        sfile.chmod(0o644)
    sfile.write_text(json.dumps(settings(campaign, workspace), indent=2))
    sfile.chmod(0o444)
    cmd = [
        "claude",
        "--restricted",
        "--tools",
        TOOLS,
        "--strict-mcp-config",
        "--settings",
        str(sfile),
        "--add-dir",
        str(campaign / "record"),
        "--add-dir",
        str(campaign / "data_pool"),
        "--permission-mode",
        "dontAsk",
    ]
    if a.model:
        cmd += ["--model", a.model]
    if a.prompt:
        cmd += ["-p", a.prompt, "--output-format", "json"]
    elif a.start:
        cmd += [a.start]
    if a.dry:
        print(" ".join(cmd))
        return
    os.chdir(workspace)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
