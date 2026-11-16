#!/bin/bash
SCR=/private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/5d05312c-4be4-4c27-90ac-8fd52c550599/scratchpad
B=~/.kaplumba/dev/wt-58-moe/build/engine-tests/moe-m32-probe
M=~/.kaplumba/dev/wt-58-moe/build/splash.metallib
waited=0
while pgrep -f '[s]erver.server|[s]erve-native|[r]un.py|[i]dent.py' >/dev/null; do sleep 60; waited=$((waited+1)); [ $waited -ge 120 ] && { echo "gave up"; exit 1; }; done
echo "idle after ${waited} min"
MOE_PROBE_CHUNKS=2048,2048,692 MOE_PROBE_V5=1 "$B" "$M" 3 iq2s iq3s iq4nl 2>&1 | grep -v "zoxide\|eval\|ZO_\|issues\|shell configuration\|If the issue\|^$"
echo study-done
