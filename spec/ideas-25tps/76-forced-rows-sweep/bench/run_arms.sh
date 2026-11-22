#!/bin/sh
# spec 76 T2: forced-rows sweep at the standing 10.7 GB config (EXPM=4950M, 2362 slots).
# One arm = one run69 call = one fresh server, queued through gpujob (one model process at a time).
# usage: sh run_arms.sh [ARM ...]   (no args = all arms, in priority order)
# Arm keys: VERIFY_ROWS (auto|all) is popped by run69 and passed as --verify-rows (serve_options.py:701 accepts only auto|all).
# fixedN goes through the env SPLASH_VERIFY_ROWS=fixedN with VERIFY_ROWS=auto (server.py:1691 forwards the CLI flag only
# when it is not auto, so the native child reads the env: NativeArguments.cpp:123).
# Greedy arms run with --greedy. Every arm writes SPLASH_EXPERT_SLOT_TRACE and SPLASH_DECODE_TRACE into its own dir.
R=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps
S=$R/76-forced-rows-sweep
OUT=$S/evidence/runs
cd /Users/zayaantaha/coding/kaplumba
BASE="EXPM=4950M;SPLASH_EXPERT_ISOLATE_BLOCKS=0"
TR_SLOT_LIM="SPLASH_EXPERT_SLOT_TRACE_LIMIT_BYTES=629145600"
TR_DEC_LIM="SPLASH_DECODE_TRACE_LIMIT_BYTES=536870912"

arm_cfg() {  # prints "greedy_flag|cfg" for ARM
  case "$1" in
    S_REF)      echo "|VERIFY_ROWS=auto";;
    S_K8)       echo "|VERIFY_ROWS=all";;
    S_K2)       echo "|VERIFY_ROWS=auto;SPLASH_VERIFY_ROWS=fixed2";;
    S_K1)       echo "|VERIFY_ROWS=auto;SPLASH_VERIFY_ROWS=fixed1";;
    S_K3)       echo "|VERIFY_ROWS=auto;SPLASH_VERIFY_ROWS=fixed3";;
    G_K8)       echo "--greedy|VERIFY_ROWS=all";;
    G_REF)      echo "--greedy|VERIFY_ROWS=auto";;
    S_REF_NOTRACE) echo "|VERIFY_ROWS=auto";;
    S_RELAX)    echo "|VERIFY_ROWS=auto;SPLASH_DRAFT_MATCH_SAMPLER=0";;
    *) echo "UNKNOWN"; return 1;;
  esac
}

ARMS="$*"; [ -z "$ARMS" ] && ARMS="S_REF S_K8 S_K2 G_K8 S_K1 S_K3 G_REF S_REF_NOTRACE S_RELAX"
for A in $ARMS; do
  SPEC=$(arm_cfg "$A") || exit 1
  G=${SPEC%%|*}; CFG=${SPEC#*|}
  D=$OUT/$A; mkdir -p $D
  if [ "$A" = "S_REF_NOTRACE" ]; then
    TRACE=""                                  # control: no tracing, to measure tracing overhead on tg/s
  else
    TRACE=";SPLASH_EXPERT_SLOT_TRACE=$D/trace.slots.jsonl;$TR_SLOT_LIM;SPLASH_DECODE_TRACE=$D/trace.decode.jsonl;$TR_DEC_LIM"
  fi
  echo "ARM $A greedy='$G' cfg='$CFG$TRACE'"
  python3 -I $R/bench_common/gpujob.py 76-$A --timeout 3600 -- python3 -u $R/69-ten-gb-no-loss/bench/run69.py $D 1 --scen tg4 $G \
    "$A:$BASE;$CFG$TRACE" > $D/run.out 2>&1
  echo "RC $A $?"
  for f in $D/$A\_1/server.log; do [ -f "$f" ] && sh $R/72-sixteen-live-tests/assert_config.sh "$f" >> $D/guard.txt 2>&1; done
done
echo ARMS-DONE
