#!/usr/bin/env bash
# Apply the researcher/operator permission boundary to one campaign (run as the operator, sudo).
# Researcher (group `mar`): read record/ and data_pool/, write requests/, own its workspace.
# Operator only: heldout/, suites/, snapshots/, eval_snapshots/, controller.log, local_executor/.
# Usage: sudo infra/researcher_access.sh <campaign_dir> <workspace_dir> <operator_user>
set -euo pipefail
C="$1"; W="$2"; OP="$3"; R=mar-researcher
chown -R "$OP":mar "$C"
chmod 750 "$C"
chmod -R u+rwX,g+rX,o-rwx "$C/record" "$C/data_pool"
chmod 640 "$C/config.yaml"
chmod 2770 "$C/requests"
for d in heldout suites snapshots eval_snapshots local_executor; do
  [ -e "$C/$d" ] && chmod -R go-rwx "$C/$d"
done
[ -e "$C/controller.log" ] && chmod 600 "$C/controller.log"
# workspace: owned by the researcher; the operator (controller) may read it for snapshots
chown -R "$R":mar "$W"
chmod -R u+rwX,g+rX,o-rwx "$W"
find "$W" -type d -exec chmod g+s {} +
setfacl -R -m u:"$OP":rX "$W"
setfacl -R -d -m u:"$OP":rX "$W"
echo "applied: campaign=$C workspace=$W operator=$OP"
