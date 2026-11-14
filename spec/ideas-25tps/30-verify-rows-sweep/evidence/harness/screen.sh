#!/bin/bash
# Spec 30 T1: screen each arm once, sequentially (one model process at a time).
D=~/.kaplumba/dev/rc30-harness
P=18932
run() { python3 $D/rc30_run.py "$1" $P "${@:2}" 2>&1; }
run s0-prod auto
run s1-cap3 auto SPLASH_VERIFY_SAMPLED_MAX_ROWS=3
run s2-cap5 auto SPLASH_VERIFY_SAMPLED_MAX_ROWS=5
run s3-cap6 auto SPLASH_VERIFY_SAMPLED_MAX_ROWS=6
run s4-cap8 auto SPLASH_VERIFY_SAMPLED_MAX_ROWS=8
run s5-all all
run s6-fixed2 fixed2
run s7-fixed3 fixed3
run s8-fixedhigh auto SPLASH_VERIFY_PRIOR=fixed_high
echo SCREEN_DONE
