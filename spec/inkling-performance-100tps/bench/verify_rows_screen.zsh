#!/bin/zsh
set -eu
out="$1"
root="$HOME/.kaplumba"
release="$root/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26"
resolved="$root/verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/d73ee533f066c279fc7893a6ba628547eb501f6472571da1516ca93903c6a057"
mkdir -p "$out"
if lsof -tiTCP:9322 -sTCP:LISTEN >/dev/null; then
  echo "Test port 9322 is occupied"
  exit 1
fi
manager=$(lsof -tiTCP:18822 -sTCP:LISTEN)
[[ "$manager" =~ '^[0-9]+$' ]]
if ! curl -sf http://127.0.0.1:9321/status | jq -e '.ready and .http.requests.active == 0 and .verify_rows == "auto" and .identity.kv.target_model_sha256 == "b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2"' >/dev/null; then
  echo "Studio is busy or its model/configuration changed"
  exit 1
fi
candidate=""
stop_candidate() {
  if [[ -n "$candidate" ]]; then
    # lockf does not forward SIGTERM to its payload. Stop the HTTP API child
    # first; it waits for the native engine to shut down.
    local child
    for child in $(pgrep -P "$candidate" || true); do kill -TERM "$child" 2>/dev/null || true; done
    wait "$candidate" 2>/dev/null || true
    candidate=""
    if lsof -tiTCP:9322 -sTCP:LISTEN >/dev/null; then
      echo "Test backend still listening after shutdown"
      return 1
    fi
  fi
}
restore() {
  trap - EXIT INT TERM
  stop_candidate
  if ! lsof -tiTCP:18822 -sTCP:LISTEN >/dev/null; then
    echo "Restoring regular Studio"
    exec "$root/bin/splash-studio" --no-open
  fi
}
trap restore EXIT INT TERM
kill -TERM "$manager"
for i in {1..100}; do
  if ! lsof -tiTCP:9321 -sTCP:LISTEN >/dev/null && ! kill -0 "$manager" 2>/dev/null; then break; fi
  sleep 0.2
done
if lsof -tiTCP:9321 -sTCP:LISTEN >/dev/null; then
  echo "Studio backend did not stop"
  exit 1
fi
round=0
for mode in auto all auto all; do
  round=$((round+1))
  echo "Arm $round: $mode"
  PYTHONPATH="$release" /usr/bin/lockf -k -t 0 /private/tmp/claude-501/kaplumba-disk.lock \
    "$release/python/bin/python3" -m server.server "$resolved" \
    --model local/inkling-2-mini --port 9322 --binary "$release/engine/splash" \
    --max-memory 17G --max-context 65536 --kv-format bf16 --verify-rows "$mode" \
    --max-cache-disk 4G --expert-memory 8G --max-concurrent-requests 2 \
    > "$out/$round-$mode-server.log" 2>&1 &
  candidate=$!
  for i in {1..90}; do
    if curl -sf http://127.0.0.1:9322/status | jq -e '.ready' >/dev/null; then break; fi
    if ! kill -0 "$candidate" 2>/dev/null; then tail -15 "$out/$round-$mode-server.log"; exit 1; fi
    sleep 1
  done
  curl -sf http://127.0.0.1:9322/status | jq -e --arg mode "$mode" '.ready and .verify_rows == $mode and .identity.kv.target_model_sha256 == "b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2" and .identity.cache.build_id == "src-d9d5be5f4da524730ec718e4996cea6481852c51960a7c97e78e9e4e867dc514"' >/dev/null
  SPLASH_DIAGNOSTIC_URL=http://127.0.0.1:9322 SPLASH_DIAGNOSTIC_SAMPLES=2 \
    SPLASH_DIAGNOSTIC_VERIFY_ROWS="$mode" node spec/inkling-performance-100tps/bench/decode_cycle_diagnostic.mjs \
    > "$out/$round-$mode.jsonl"
  cat "$out/$round-$mode.jsonl"
  stop_candidate
done
