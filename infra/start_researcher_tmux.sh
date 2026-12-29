#!/usr/bin/env bash
# Operator: start (or resume) the researcher's interactive session in tmux, detached.
# Usage: infra/start_researcher_tmux.sh <campaign_dir> <workspace_dir> [resume]
set -euo pipefail
C="$1"; W="$2"; NAME="researcher-$(basename "$C")"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
FIRST="You are the researcher for this campaign. Read CLAUDE.md in this directory, then run miniathanor campaign resume and begin."
if [ "${3:-}" = "resume" ]; then
  FIRST="Session restarted. Run miniathanor campaign resume, re-arm your Monitor on miniathanor events --follow, and continue."
fi
tmux new-session -d -s "$NAME" -c "$W" \
  "python3 -I $HERE/infra/researcher_session.py --campaign $C --workspace $W --start \"$FIRST\"; echo SESSION ENDED; sleep 86400"
echo "started tmux session $NAME (attach: tmux attach -t $NAME)"
