#!/bin/bash
# T6a load probe: pause Studio, start the dev engine via wrappers/dev.sh on SELECTION (Q4|Q8), log per-pipeline
# compile times, wait for /status ready (up to SC117_START_TIMEOUT), run one short greedy generation, stop, ALWAYS restore Studio.
# Usage: devprobe.sh OUTDIR [Q4|Q8]
set -uo pipefail
out=$1; arm=${2:-Q4}; mkdir -p "$out"
here=$(cd "$(dirname "$0")" && pwd)
log(){ printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$out/driver.log"; }
. "$here/studio_ctl.sh"
sel=$HOME/Library/Application\ Support/Splash/models/.resolved
case $arm in Q4) h=c4fb2c299e5014ddb6bcbc561f28940a3be44bc12e335beabb035e4f04867e9d;; Q8) h=0cd8daa7d45efab27b8da52a27e9e8f0a352e636e5e033621e24199c20dceee1;; esac
port=19117; srv=""
cleanup(){ [ -n "$srv" ] && kill -TERM -- -"$srv" 2>/dev/null; for _ in $(seq 1 60); do pgrep -f "$out" >/dev/null || break; sleep 1; done; pgrep -f 'build/splash serve-native' >/dev/null && pkill -9 -f 'build/splash serve-native'; restore; }
trap cleanup EXIT
trap 'log signal; exit 130' INT TERM
log "swap before: $(sysctl -n vm.swapusage)"
stop_studio; sleep 3; top -l 1 -n 0 | grep PhysMem | tee -a "$out/driver.log"
t0=$(date +%s)
setsid_cmd=("$here/../wrappers/dev.sh" -m server.server "$sel/$h" --model local/sc117-$arm --port $port --max-memory 17G --max-context 65536 --kv-format bf16)
( cd / && exec perl -e 'setpgrp(0,0); exec @ARGV' -- "${setsid_cmd[@]}" ) </dev/null >"$out/server.log" 2>&1 &
srv=$!
log "server pid $srv"
ready=0
while kill -0 $srv 2>/dev/null; do
  if curl -sf -m 3 localhost:$port/status 2>/dev/null | grep -q '"ready": *true'; then ready=1; break; fi
  sleep 5
done
log "ready=$ready after $(( $(date +%s) - t0 )) s"
grep -o '\[pipeline\] end .*' "$out/server.log" | sort -k4 -g -r | head -15 | tee -a "$out/driver.log"
if [ $ready = 1 ]; then
  ep=$(pgrep -f 'build/splash serve-native' | head -1)
  curl -s -m 600 localhost:$port/v1/chat/completions -H 'Content-Type: application/json' \
   -d '{"model":"local/sc117-'$arm'","messages":[{"role":"user","content":"Write two sentences about the sea."}],"max_tokens":64,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' >"$out/gen.json"
  log "gen: $(head -c 600 "$out/gen.json")"
  footprint -p "$ep" 2>/dev/null | grep -i 'phys_footprint' | tee -a "$out/driver.log"
  curl -s -m 10 localhost:$port/status >"$out/status.json"
fi
log "swap after: $(sysctl -n vm.swapusage)"
