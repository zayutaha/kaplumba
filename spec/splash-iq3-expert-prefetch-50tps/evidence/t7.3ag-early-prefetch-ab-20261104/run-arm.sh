#!/bin/zsh
set -euo pipefail
E=/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3ag-early-prefetch-ab-20261104
BRIDGE=/private/tmp/splash-early-prefetch-one-expert
BIN=/private/tmp/splash-early-prefetch-one-expert/build/splash
TARGET=/private/tmp/qfn-mtp-server-models/.resolved/d920f20848544adbd281e7006013771596e8e13bed377c88cc79706ff081b3c0
DRAFT=/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/mtp-Qwen3.8-Flash-Next-Q8_0.gguf
PORT=8776
ARM=${1:?use A1, B1, A2, or B2}
case "$ARM" in
  A1|A2) EARLY=0 ;;
  B1|B2) EARLY=1 ;;
  *) print -u2 "invalid arm $ARM"; exit 2 ;;
esac
OUT="$E/$ARM"
[[ ! -e "$OUT" ]] || { print -u2 "refusing to overwrite $OUT"; exit 1; }
mkdir -m 700 "$OUT"
SERVER_PID=''
PYTHON_PID=''
NATIVE_PID=''
SAMPLER_PID=''
stop_all() {
  if [[ -z "$PYTHON_PID" && -n "$SERVER_PID" ]]; then PYTHON_PID=$(pgrep -P "$SERVER_PID" | head -1 || true); fi
  if [[ -n "$PYTHON_PID" ]] && kill -0 "$PYTHON_PID" 2>/dev/null; then kill -INT "$PYTHON_PID" 2>/dev/null || true; fi
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then wait "$SERVER_PID" || true; fi
  if [[ -n "$SAMPLER_PID" ]] && kill -0 "$SAMPLER_PID" 2>/dev/null; then kill -INT "$SAMPLER_PID" 2>/dev/null || true; wait "$SAMPLER_PID" || true; fi
}
trap stop_all EXIT INT TERM
for f in "$OUT/server.log" "$OUT/status-before.json" "$OUT/status-after.json" "$OUT/response.json" "$OUT/footprint.jsonl"; do
  [[ ! -e "$f" ]] || { print -u2 "refusing to overwrite $f"; exit 1; }
done
cd "$BRIDGE"
unset SPLASH_EXPERT_PREDICTOR_SHADOW_DIR SPLASH_EXPERT_PREDICTOR_SHADOW_IDENTITY SPLASH_EXPERT_PREDICTOR_SHADOW_QUANT SPLASH_EXPERT_PREDICTOR_SHADOW_FANOUT SPLASH_EXPERT_PREDICTOR_ADMISSION_EXPERTS SPLASH_EXPERT_PREDICTOR_ADMISSION_BYTES SPLASH_EXPERT_PREFETCH_DISABLE SPLASH_EXPERT_READ_AHEAD SPLASH_SLOT_TRACE SPLASH_MOE_TRACE SPLASH_DECODE_TRACE SPLASH_TRACE_DIR SPLASH_EXPERT_TRACE SPLASH_EXPERT_PREDICTOR_TRACE
export SPLASH_FORCE_LOAD=1
export SPLASH_EXPERT_CACHE_POLICY=lru
export SPLASH_EXPERT_EARLY_PREFETCH="$EARLY"
export SPLASH_EXPERT_PREDICTOR_ADMISSION=0
export SPLASH_EXPERT_PREFETCH_LIMIT=1
uv run --python 3.12 --with-requirements install/requirements.txt \
  python -u -m server.server "$TARGET" --model local/qfn-mtp-prefill-check --binary "$BIN" \
  --port "$PORT" --max-context 8192 --expert-memory 6G --mtp-model "$DRAFT" \
  > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
print "arm=$ARM early=$EARLY wrapper_pid=$SERVER_PID"
READY=0
for i in {1..240}; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then cat "$OUT/server.log"; exit 1; fi
  STATUS_BODY=$(curl -fsS --max-time 2 "http://127.0.0.1:$PORT/status" 2>/dev/null || true)
  if [[ -n "$STATUS_BODY" ]] && print -r -- "$STATUS_BODY" | ruby -rjson -e 'exit(JSON.parse(STDIN.read)["ready"] ? 0 : 1)' 2>/dev/null; then READY=1; break; fi
  sleep 1
done
[[ "$READY" == 1 ]] || { cat "$OUT/server.log"; exit 1; }
print -r -- "$STATUS_BODY" > "$OUT/status-before.json"
NATIVE_PID=$(pgrep -f "^${BIN} serve-native " | head -1 || true)
PYTHON_PID=$(pgrep -P "$SERVER_PID" | head -1 || true)
[[ -n "$NATIVE_PID" && -n "$PYTHON_PID" ]] || { print -u2 'server/native PID not found'; exit 1; }
ruby -rjson -e 's=JSON.parse(STDIN.read); abort("target identity mismatch") unless s.dig("identity","kv","target_model_sha256")=="255404e4cbc9c6fb1b1f37ff13595253a7dc437f6da190e96ae7001eb06e452e"; abort("expected LRU") unless s.dig("streamed_experts","replacement_policy")=="lru"; abort("read-ahead policy mismatch") unless s.dig("streamed_experts","read_ahead_policy","mode")=="baseline"; abort("server not ready") unless s["ready"]; puts "early_prefetch=#{ENV.fetch("SPLASH_EXPERT_EARLY_PREFETCH")} guard_budget=#{s.dig("phase_memory","live_process_guard_budget_bytes")} staging_bytes=#{s.dig("streamed_experts","staging_bytes")} arena_bytes=#{s.dig("streamed_experts","arena_bytes")}"' < "$OUT/status-before.json"
ruby /Users/zayaantaha/coding/kaplumba/spec/splash-mtp-memory-lifetime/research-tools/phase_footprint.rb "$NATIVE_PID" "$OUT/footprint.jsonl" 0.5 > "$OUT/footprint-sampler.log" 2>&1 &
SAMPLER_PID=$!
sysctl -n vm.swapusage > "$OUT/swap-before.txt"
top -l 1 -n 0 | grep PhysMem > "$OUT/physmem-before.txt"
curl -fsS --max-time 900 -H 'Content-Type: application/json' --data-binary "@$E/request.json" \
  "http://127.0.0.1:$PORT/v1/chat/completions" > "$OUT/response.json"
STATUS_BODY=$(curl -fsS --max-time 10 "http://127.0.0.1:$PORT/status")
print -r -- "$STATUS_BODY" > "$OUT/status-after.json"
sysctl -n vm.swapusage > "$OUT/swap-after.txt"
top -l 1 -n 0 | grep PhysMem > "$OUT/physmem-after.txt"
ruby -rjson -rdigest -e 'r=JSON.parse(File.read(ARGV[0])); s=JSON.parse(File.read(ARGV[1])); content=r.dig("choices",0,"message","content"); abort("HTTP response is invalid") unless content.is_a?(String) && !content.empty?; abort("expected exactly 128 outputs") unless r.dig("usage","completion_tokens")==128; abort("request failed or wrong count") unless s.dig("requests","completed")==1 && s.dig("requests","failed")==0; puts JSON.generate({completion_tokens:r.dig("usage","completion_tokens"),assistant_sha256:Digest::SHA256.hexdigest(content),ttft_ms:r.dig("metrics","ttft_ms"),decode_tokens_per_second:r.dig("metrics","decode_tokens_per_second"),prefetch_read_bytes:s.dig("streamed_experts","decode","prefetch_read_bytes"),prefetch_useful_bytes:s.dig("streamed_experts","decode","prefetch_useful_bytes"),prefetch_unused_bytes:s.dig("streamed_experts","decode","prefetch_unused_bytes"),decode_output_tokens:s.dig("metrics","decode_output_tokens"),staging_bytes:s.dig("streamed_experts","staging_bytes"),arena_bytes:s.dig("streamed_experts","arena_bytes"),completed:s.dig("requests","completed"),failed:s.dig("requests","failed"),memory_pressure:s["memory_pressure"],thermal_state:s["thermal_state"]})' "$OUT/response.json" "$OUT/status-after.json" > "$OUT/summary.json"
print "request complete for $ARM; stopping cleanly"
kill -INT "$PYTHON_PID"
for i in {1..120}; do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
if kill -0 "$SERVER_PID" 2>/dev/null; then print -u2 'server did not stop cleanly'; exit 1; fi
wait "$SERVER_PID" || true
SERVER_PID=''; PYTHON_PID=''; NATIVE_PID=''
if kill -0 "$SAMPLER_PID" 2>/dev/null; then kill -INT "$SAMPLER_PID" 2>/dev/null || true; wait "$SAMPLER_PID" || true; fi
SAMPLER_PID=''
printf 'early_prefetch=%s\n' "$EARLY" > "$OUT/config.txt"
shasum -a 256 "$BIN" "$E/request.json" "$E/run-arm.sh" "$OUT/config.txt" "$OUT/server.log" "$OUT/status-before.json" "$OUT/status-after.json" "$OUT/response.json" "$OUT/summary.json" "$OUT/footprint.jsonl" "$OUT/swap-before.txt" "$OUT/swap-after.txt" "$OUT/physmem-before.txt" "$OUT/physmem-after.txt" > "$OUT/SHA256SUMS"
print "finished $ARM"
