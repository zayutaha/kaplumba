#!/bin/bash
# spec 73: memory guard + completion watcher for keeper waves. Usage: keeperwatch.sh <session:wave>...
SPEC="$(cd "$(dirname "$0")/.." && pwd)"; LOG="$SPEC/work/keeperwatch.log"
swap0=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'); echo "$(date +%T) start swap0=${swap0}M $*" >> "$LOG"
while true; do
  line=$(top -l 1 -n 0 | grep PhysMem); u=$(echo "$line" | sed -E 's/.* ([0-9.]+)([KMGT]) unused.*/\1 \2/')
  set -- $u; case $2 in K) mb=0;; M) mb=${1%.*};; G) mb=$(echo "$1*1024" | bc | cut -d. -f1);; T) mb=999999;; esac
  sw=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'); dsw=$(echo "$sw - $swap0" | bc | cut -d. -f1)
  all_done=1; status=""
  # per-keeper RSS cap: kill only the keeper whose process tree exceeds KEEPER_RSS_MB (default 2500)
  for k in $KEEPERS; do IFS=: read -r s _w _p kcap <<< "$k"; pp=$(tmux display -p -t "$s" '#{pane_pid}' 2>/dev/null) || continue
    pids="$pp"; frontier="$pp"; while [ -n "$frontier" ]; do nxt=""; for q in $frontier; do c=$(pgrep -P "$q" | tr '\n' ' '); nxt="$nxt $c"; done; frontier=$(echo $nxt); pids="$pids $frontier"; done
    rss=$(ps -o rss= -p $(echo $pids | tr ' ' ',') 2>/dev/null | awk '{s+=$1} END {print int(s/1024)}')
    status="$status $s=${rss}MB"
    if [ "${rss:-0}" -gt "${kcap:-${KEEPER_RSS_MB:-2500}}" ]; then echo "$(date +%T) RSS CAP $s=${rss}MB -> killing $s only" >> "$LOG"; tmux kill-session -t "$s"; fi
  done
  for k in $KEEPERS; do IFS=: read -r s w part <<< "$k"
    n=$(find "$SPEC/work/$w" -maxdepth 1 -name 'w*.md' -size +200c | wc -l | tr -d ' '); status="$status | $s:$n"
    grep -q 'WAVE COMPLETE' "$SPEC/work/$w/DONE$part.md" 2>/dev/null || all_done=0; done
  echo "$(date +%T) unused=${mb}M dswap=${dsw}M lvl=$(sysctl -n kern.memorystatus_vm_pressure_level) $status" >> "$LOG"
  lvl=$(sysctl -n kern.memorystatus_vm_pressure_level)   # 1 normal, 2 warn, 4 critical
  if [ "$lvl" -ge 4 ] || [ "$dsw" -gt 2048 ] || { [ "$mb" -lt 300 ] && [ "$dsw" -gt 512 ]; }; then
    echo "$(date +%T) CRITICAL lvl=$lvl unused=${mb}M dswap=${dsw}M -> stopping all hy4k keepers" >> "$LOG"; for k in $KEEPERS; do tmux kill-session -t "${k%%:*}" 2>/dev/null; done
    echo "CRITICAL memory: stopped keepers (unused=${mb}M dswap=${dsw}M)"; exit 2; fi
  # auto-restart a dead/capped keeper whose part is unfinished, only under normal pressure, max 5 per part
  if [ "$lvl" -eq 1 ]; then for k in $KEEPERS; do IFS=: read -r s w part <<< "$k"
    tmux has-session -t "$s" 2>/dev/null && continue
    grep -q 'WAVE COMPLETE' "$SPEC/work/$w/DONE$part.md" 2>/dev/null && continue
    rf="$SPEC/work/.restarts-$s"; r=$(cat "$rf" 2>/dev/null || echo 0); [ "$r" -ge 5 ] && continue
    echo $((r+1)) > "$rf"; echo "$(date +%T) restart $s (#$((r+1)))" >> "$LOG"; "$SPEC/bin/keeper.sh" start "$s" "$w" "$part" >/dev/null; sleep 20
  done; fi
  [ $all_done = 1 ] && { echo "ALL WAVES COMPLETE $status"; exit 0; }
  sleep 60
done
