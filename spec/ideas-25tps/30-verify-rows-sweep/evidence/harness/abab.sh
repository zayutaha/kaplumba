#!/bin/bash
D=~/.kaplumba/dev/rc30-harness
P=18932
run() { python3 $D/rc30_run.py "$1" $P "${@:2}" 2>&1; }
run a1-prod auto
run b1-fixedhigh auto SPLASH_VERIFY_PRIOR=fixed_high
run a2-prod auto
run b2-fixedhigh auto SPLASH_VERIFY_PRIOR=fixed_high
run a3-prod auto
run b3-fixedhigh auto SPLASH_VERIFY_PRIOR=fixed_high
echo ABAB_DONE
