#!/bin/bash
# AGENTS.md sec.3 sabotage check: each control must pass, each sabotaged path must abort or change.
cd "$(dirname "$0")"
T=~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl
echo "# sabotage checks (layer scope, 93 slots, ACTIVE=8). control then sabotaged."
run() { echo "## $*"; nice -n 19 env "$@" ruby sim27.rb "$T" 93 2>&1 | grep -v -i "zoxide\|issues\|Disable this\|Please ensure\|^$" | tail -2 | cut -c1-220; echo "exit=${PIPESTATUS[0]}"; }
run MODE=trunc K=4
run MODE=trunc K=4 SABOTAGE=trunc_off
run MODE=admit J=3 ADMIT=none
run MODE=admit J=3 ADMIT=none SABOTAGE=admit_all
run MODE=keep PREC=1.0
run MODE=keep PREC=1.0 SABOTAGE=keep_inverted
