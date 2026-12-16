# Studio pause/restore helpers (copied from live.sh). Caller defines $out and log().
restore(){
  log "restore: launching Studio"
  if ! lsof -nP -iTCP:18822 -sTCP:LISTEN >/dev/null 2>&1; then
    nohup "$HOME/.kaplumba/bin/splash-studio" --no-open >"$out/studio-restart.log" 2>&1 </dev/null &
    disown || true
  fi
  ok=0
  for _ in $(seq 1 180); do
    if curl -sf -m 5 localhost:18821/v1/models | grep -q inkling; then ok=1; break; fi
    sleep 5
  done
  [ $ok = 1 ] || { log "RESTORE FAILED: gateway not serving Inkling after 15 min"; return 1; }
  curl -s -m 10 localhost:18822/models >"$out/restore-models.json" || true
  resp=$(curl -s -m 300 localhost:18821/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"local/inkling-2-mini","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":16,"temperature":0}')
  echo "$resp" >"$out/restore-generation.json"
  if echo "$resp" | grep -q '"content"'; then log "restore OK: Inkling health + generation"; else log "RESTORE FAILED: generation $resp"; return 1; fi
}
stop_studio(){
  pids=$(pgrep -f 'studio-model-manager --no-open'; pgrep -f 'server.studio_gateway'; pgrep -f "server.server $HOME/.kaplumba/studio-runtime/inkling-unbound-model"; pgrep -f 'studio-runtime/engine/splash serve-native')
  log "stopping Studio pids: $(echo $pids)"
  [ -n "$pids" ] && kill $pids 2>/dev/null
  for _ in $(seq 1 60); do pgrep -f 'serve-native' >/dev/null || break; sleep 1; done
  pgrep -fl 'serve-native' && { log "engine still alive after 60s; SIGKILL studio engine"; pkill -9 -f 'studio-runtime/engine/splash serve-native'; sleep 3; }
  for p in 18821 18822 9321; do lsof -nP -iTCP:$p -sTCP:LISTEN >/dev/null 2>&1 && log "WARNING port $p still listening"; done
  return 0
}
