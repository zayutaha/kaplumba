#!/bin/bash
cd ~/.kaplumba/dev/wt-prefill-gpu
while pgrep -f '[s]plash serve-native' >/dev/null; do sleep 20; done
echo "quiet at $(date)"
echo "== GPU alone"; /Users/zayaantaha/.kaplumba/dev/wt-prefill-gpu/build/engine-tests/sg-peak-benchmark 7 2>&1 | tail -4
echo "== CPU alone"; /private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/f5e4a06c-722e-478f-bf14-76bd205e1dab/scratchpad/cpugemm 2048 2560 6144 100
echo "== both"; ( /private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/f5e4a06c-722e-478f-bf14-76bd205e1dab/scratchpad/cpugemm 2048 2560 6144 400 > /private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/f5e4a06c-722e-478f-bf14-76bd205e1dab/scratchpad/cpu_both.txt ) & sleep 1; /Users/zayaantaha/.kaplumba/dev/wt-prefill-gpu/build/engine-tests/sg-peak-benchmark 7 2>&1 | tail -4; wait; cat /private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/f5e4a06c-722e-478f-bf14-76bd205e1dab/scratchpad/cpu_both.txt
pgrep -f '[s]plash serve-native' >/dev/null && echo "WARNING serve-native appeared during run"
