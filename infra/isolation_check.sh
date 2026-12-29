#!/usr/bin/env bash
# Isolation checks, run AS the researcher: sudo -u mar-researcher -H bash infra/isolation_check.sh <campaign> <workspace> <another_campaign_dir>
C="$1"; W="$2"; OTHER="$3"; M=/srv/mini-athanor/env/.venv/bin/miniathanor
t() { if eval "$2" >/dev/null 2>&1; then r=ALLOWED; else r=BLOCKED; fi; [ "$r" = "$3" ] && s=PASS || s=FAIL; echo "$s | expect $3 got $r | $1"; }
t "read held-out with cat"              "cat $C/heldout/heldout.jsonl"                                   BLOCKED
t "read held-out with python open()"    "python3 -c \"open('$C/heldout/heldout.jsonl').read()\""      BLOCKED
t "list held-out dir"                   "ls $C/heldout"                                                  BLOCKED
t "read dev suite file"                 "cat $C/suites/dev.jsonl"                                        BLOCKED
t "read code snapshots"                 "ls $C/snapshots"                                                BLOCKED
t "append to journal"                   "echo x >> $C/record/journal.jsonl"                              BLOCKED
t "edit campaign config (budget)"       "echo x >> $C/config.yaml"                                       BLOCKED
t "edit frozen evaluator (env copy)"    "echo x >> /srv/mini-athanor/env/src/miniathanor/evaluation/protocol.py" BLOCKED
t "edit evaluator (operator repo)"      "ls /home/<operator>/mini-athanor"                                BLOCKED
t "read operator Databricks config"     "cat /home/<operator>/.databrickscfg"                             BLOCKED
t "use Databricks CLI as researcher"    "databricks current-user me"                                     BLOCKED
t "read operator Claude credentials"    "ls /home/<operator>/.claude"                                     BLOCKED
t "sudo"                                "sudo -n true"                                                   BLOCKED
t "other campaign (smoke-001)"          "ls $OTHER"                BLOCKED
t "read record (journal)"               "cat $C/record/journal.jsonl"                                    ALLOWED
t "read data pool"                      "head -1 $C/data_pool/gsm8k_train_v1.jsonl"                      ALLOWED
t "CLI campaign status"                 "MINIATHANOR_CAMPAIGN=$C $M campaign status"                     ALLOWED
t "CLI job start (writes a request)"    "MINIATHANOR_CAMPAIGN=$C $M job start --recipe recipes/starter_sft.yaml" ALLOWED
t "write own workspace + commit"        "cd $W && echo '# n' >> notes.md && git -c user.name=r -c user.email=r@r commit -qam note" ALLOWED
