#!/bin/bash
# usage: run1.sh <label> <env assignments...> -- <probe args...>
B=~/.kaplumba/dev/wt-58-moe/build/engine-tests/moe-m32-probe
M=~/.kaplumba/dev/wt-58-moe/build/splash.metallib
label=$1; shift
envs=()
while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
if pgrep -f '[s]erver.server|[s]erve-native|[r]un.py|[i]dent.py' >/dev/null; then echo "[$label] BUSY, skipped"; exit 75; fi
echo "== $label"
env "${envs[@]}" "$B" "$M" "$@" 2>&1 | grep -v "zoxide\|eval\|ZO_\|issues\|shell configuration\|If the issue\|^dispatch\|^$"
