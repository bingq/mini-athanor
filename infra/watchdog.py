"""Operator watchdog for one campaign (no research logic).

Every 60 s:
- if the research window (max_campaign_hours) is over: journal it, stop the researcher session,
  `campaign stop` (the controller finishes running work, then exits), and exit;
- else if the researcher tmux session is gone or its Claude process ended: restart it in resume
  mode and journal an operator action;
- push each new terminal job/eval event (and rejected requests) into the researcher's session as
  a message, as Athanor's services do (Appendix A: "its journal line is pushed into the agent's
  session as a message"). Text typed while the agent is busy is queued by Claude Code.

Usage: python infra/watchdog.py --campaign C --workspace W
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from miniathanor.config import Campaign, budget_report  # noqa: E402
from miniathanor.record import Journal, load_state  # noqa: E402


def tmux(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["tmux", *a], capture_output=True, text=True)


def session_alive(name: str) -> bool:
    if tmux("has-session", "-t", name).returncode != 0:
        return False
    pane = tmux("capture-pane", "-p", "-t", name, "-S", "-5").stdout
    return "SESSION ENDED" not in pane


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args()
    c = Campaign.load(Path(a.campaign))
    j = Journal(c.record)
    name = f"researcher-{c.root.name}"
    restarts = 0
    ev = c.record / "events.jsonl"
    pos = ev.stat().st_size if ev.exists() else 0
    push = ("SUCCESS", "FAILED", "ERROR", "TIMEDOUT", "CANCELED", "rejected")
    while True:
        if ev.exists() and ev.stat().st_size > pos:
            with open(ev) as f:
                f.seek(pos)
                new = f.read()
                pos = f.tell()
            for line in new.splitlines():
                if any(k in line for k in push) and session_alive(name):
                    msg = "[environment event] " + line.strip()
                    tmux("send-keys", "-t", name, "-l", msg)
                    tmux("send-keys", "-t", name, "Enter")
        pane = tmux("capture-pane", "-p", "-t", name).stdout
        if "Yes, I trust this folder" in pane or "Yes, add it" in pane:  # Claude Code trust prompt
            tmux("send-keys", "-t", name, "Down")
            time.sleep(1)
            tmux("send-keys", "-t", name, "Enter")
            j.append(
                "operator",
                "operator_action",
                None,
                action="watchdog accepted a Claude Code folder-trust prompt (infrastructure)",
            )
            time.sleep(5)
            continue
        st = load_state(c.record)
        if st.campaign.get("status") == "closed":
            return
        r = budget_report(c, st)
        if (
            st.campaign.get("status") == "open"
            and r["campaign_hours_elapsed"] >= r["campaign_hours_max"]
        ):
            j.append("operator", "research_window_closed", None, **r)
            tmux("kill-session", "-t", name)
            j.append("operator", "campaign_stop", None, reason="research window over")
            j.event("campaign stop (research window over)")
            return
        if st.campaign.get("status") == "open" and not session_alive(name):
            tmux("kill-session", "-t", name)
            restarts += 1
            j.append(
                "operator",
                "researcher_restarted",
                None,
                restart=restarts,
                reason="researcher session ended or missing",
            )
            subprocess.run(
                [
                    str(HERE / "infra" / "start_researcher_tmux.sh"),
                    str(c.root),
                    a.workspace,
                    "resume",
                ],
                check=False,
            )
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
