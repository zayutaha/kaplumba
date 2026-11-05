#!/bin/bash
# usage: sweep.sh <phase fresh|aged>
D=/private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/975e1dd6-8139-4dc3-942e-4c2dfad8429f/scratchpad/rp
R=$HOME/.kaplumba/scratch-repack-test; LAY=0,4,8,12,16,20,24,28,32,36,40,44
OUT=/Users/zayaantaha/coding/kaplumba/spec/splash-ssd-read-ceiling/evidence/small-repack-sweep.csv
ph=$1
for rep in 1 2 3; do for k in 1 2 4 8; do for qd in 1 2 4 8 16; do
  for f in B A; do
    while $D/busy.sh; do sleep 20; done
    if [ $f = B ]; then file=$R/repacked.bin; tab=$R/repack_table.txt; else file=$R/orig_layout.bin; tab=$R/orig_table.txt; fi
    /usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock $D/repack_test2 sweep $file $f $tab $LAY $k $qd ${ph}_${f}_r$rep $OUT 2>>$D/sweep.log || echo "FAILED $ph $f k=$k qd=$qd" >> $D/sweep.log
  done
done; done; done
echo "SWEEP $ph DONE $(date)" >> $D/sweep.log
