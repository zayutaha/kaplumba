#!/bin/sh
# spec 83 T2: ABAB live test. A = original shard 1, B = fused shard 1, swapped via the app's target symlink.
# Always restores the original link on exit.
R=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps
OUT=$R/83-fused-gate-up-gguf/evidence/ab
RES="$HOME/Library/Application Support/Splash/models/.resolved/7dd3f727b98732df71d83aebd92c7c94ad08cf519de3911c033076f33fe5a71e/target"
NAME=Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf
DIR=$HOME/.kaplumba/models/splash-iq3-abliterated/IQ3_S
ORIG=$DIR/$NAME
FUSED=$DIR/fused83-00001-of-00002.gguf
cleanup() { pkill -f "server.server.*--port 19069" 2>/dev/null; sleep 2; pkill -9 -f "server.server.*--port 19069" 2>/dev/null; }
restore() { cleanup; ln -sfn "$ORIG" "$RES/$NAME"; }
trap restore EXIT
trap "restore; exit 1" INT TERM
cd /Users/zayaantaha/coding/kaplumba
BASE="EXPM=4950M;SPLASH_EXPERT_ISOLATE_BLOCKS=0"
for STEP in S:A S:B S:A S:B G:A G:B; do
  MODE=${STEP%%:*}; ARM=${STEP#*:}; G=""; [ $MODE = G ] && G=--greedy
  if [ $ARM = A ]; then ln -sfn "$ORIG" "$RES/$NAME"; else ln -sfn "$FUSED" "$RES/$NAME"; fi
  N=$(ls -d $OUT/${MODE}_${ARM}_* 2>/dev/null | wc -l | tr -d ' '); D=$OUT/${MODE}_${ARM}_$((N+1)); mkdir -p $D
  echo "STEP $MODE $ARM -> $(readlink "$RES/$NAME") dir $D"
  python3 -I $R/bench_common/gpujob.py 83-$MODE$ARM --timeout 3600 -- python3 -u $R/69-ten-gb-no-loss/bench/run69.py $D 1 --scen tg4 $G \
    "$ARM:$BASE" > $D/run.out 2>&1
  RC=$?; cleanup
  echo "RC $RC $(tail -2 $D/run.out | tr '\n' ' ')"; top -l 1 -n 0 | grep PhysMem
done
echo AB-DONE
