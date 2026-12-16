#!/bin/bash
# T2b/T3 Studio check: through the real manager (18822) and gateway (18821) select Q4, generate, select Q8, generate,
# then ALWAYS select Inkling again and verify health + generation. Usage: studio_check.sh OUTDIR
set -uo pipefail
out=$1; mkdir -p "$out"
INK=current-inkling-2-mini
log(){ printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$out/check.log"; }
wait_active(){ # id
  for _ in $(seq 1 240); do
    m=$(curl -s -m 5 localhost:18822/models)
    if echo "$m" | python3 -c "import json,sys;d=json.load(sys.stdin);sys.exit(0 if d['active_id']=='$1' and not d['switching'] else 1)" 2>/dev/null; then
      for _ in $(seq 1 120); do curl -sf -m 5 localhost:18821/v1/models >/dev/null && return 0; sleep 2; done; return 1
    fi
    sleep 3
  done; return 1; }
gen(){ # label
  sid=$(curl -s -m 5 localhost:18821/v1/models | python3 -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")
  t0=$(date +%s)
  r=$(curl -s -m 600 localhost:18821/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\":\"$sid\",\"messages\":[{\"role\":\"user\",\"content\":\"In three sentences, describe a lighthouse at dawn.\"}],\"max_tokens\":400,\"temperature\":0}")
  echo "$r" > "$out/gen-$1.json"
  txt=$(echo "$r" | python3 -c "import json,sys;d=json.load(sys.stdin);m=d['choices'][0]['message'];print(('ANSWER: '+(m.get('content') or '')[:200] if m.get('content') else 'THINKING-ONLY: '+(m.get('reasoning_content') or '')[:200]).replace(chr(10),' ') if (m.get('content') or m.get('reasoning_content')) else '')" 2>/dev/null)
  bin=$(ps -axo command | grep -E 'serve-native' | grep -v grep | awk '{print $1}' | head -1)
  log "$1 served_id=$sid engine=$bin secs=$(( $(date +%s)-t0 )) text: $txt"
  [ -n "$txt" ]; }
select_id(){ curl -s -m 30 localhost:18822/select -H 'Content-Type: application/json' -d "{\"id\":\"$1\"}" >>"$out/select.log"; echo >>"$out/select.log"; }
restore(){ log "restore: selecting Inkling"; select_id $INK; if wait_active $INK && gen inkling-restored; then log "RESTORE OK"; else log "RESTORE FAILED"; fi; }
trap restore EXIT
curl -s -m 5 localhost:18822/models > "$out/models-before.json"
ids=$(python3 -c "import json;d=json.load(open('$out/models-before.json'));print(' '.join(m['id'] for m in d['models'] if m['enabled'] and 'sc117' in m['id']))")
log "SC117 picker entries: $ids"
for id in $ids; do
  log "select $id"; select_id "$id"
  if wait_active "$id"; then gen "$id" || log "FAIL generation $id"; else log "FAIL switch $id"; fi
  fp=$(for p in $(pgrep -f 'serve-native'); do footprint -p $p -f bytes --noCategories 2>/dev/null | grep -E 'phys_footprint(_peak)?:'; done | tr '\n' ' ')
  log "$id footprint: $fp"
done
