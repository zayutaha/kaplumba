#!/bin/bash
D=/private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/975e1dd6-8139-4dc3-942e-4c2dfad8429f/scratchpad/rp
while [ $(date +%H%M) -lt 1521 ]; do sleep 15; done
for r in 1 2 3; do $D/round.sh aged$r; done
R=$HOME/.kaplumba/scratch-repack-test; OUT=/Users/zayaantaha/coding/kaplumba/spec/splash-ssd-read-ceiling/evidence/small-repack-rand.csv
for f in repacked orig_layout; do for sz in 2097152 8388608; do
  while $D/busy.sh; do sleep 20; done
  /usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock $D/repack_test rand $R/$f.bin $sz 8 4294967296 aged_${f}_$sz $OUT 2>>$D/replay.log
done; done
echo "ALL DONE $(date)" >> $D/replay.log
