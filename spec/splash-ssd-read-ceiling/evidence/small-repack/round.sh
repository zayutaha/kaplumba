#!/bin/bash
# usage: round.sh <round-tag> ; one interleaved pass over 6 arms, each under lockf, abort-and-retry if busy
D=/private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/975e1dd6-8139-4dc3-942e-4c2dfad8429f/scratchpad/rp
RP=$D/repack_test; LOCK=/private/tmp/claude-501/kaplumba-disk.lock
S1=/private/tmp/kaplumba-splash-ggufs/iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
SETS=/private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/975e1dd6-8139-4dc3-942e-4c2dfad8429f/scratchpad/read-ab/sets.txt
R=~/.kaplumba/scratch-repack-test; LAY=0,4,8,12,16,20,24,28,32,36,40,44
OUT=/Users/zayaantaha/coding/kaplumba/spec/splash-ssd-read-ceiling/evidence/small-repack.csv
tag=$1
arm() { # label file A|B table window
  while $D/busy.sh; do sleep 20; done
  /usr/bin/lockf -k $LOCK $RP replay "$2" "$3" "$4" $SETS $LAY "$5" "${tag}_$1" $OUT 2>>$D/replay.log || echo "ARM FAILED $1 rc=$?" | tee -a $D/replay.log
}
arm A_today_frag  $S1            A $R/frag_table.txt   1
arm A_today_clean $R/orig_layout.bin A $R/orig_table.txt 1
arm B_clean       $R/repacked.bin    B $R/repack_table.txt 1
arm A_pipe2_clean $R/orig_layout.bin A $R/orig_table.txt 2
arm B_pipe2_clean $R/repacked.bin    B $R/repack_table.txt 2
arm B_pipe4_clean $R/repacked.bin    B $R/repack_table.txt 4
echo "round $tag done $(date)" >> $D/replay.log
