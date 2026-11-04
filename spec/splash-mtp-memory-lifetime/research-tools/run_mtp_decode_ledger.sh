#!/bin/bash
# One MTP allocation-ledger run: the oracle's MTP decode scenario (target +
# standalone MTP, prefills of 1/9/2050 tokens, 24 output tokens each, then a
# target-only decode) with macOS phys_footprint sampled throughout.
#
# Usage: run_mtp_decode_ledger.sh EVIDENCE_DIR [MTP_GGUF] [EXPERT_MEMORY]
set -uo pipefail

ROOT=/private/tmp/splash-s2-integrated
EVID=${1:?evidence directory}
MTP=${2:-/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/mtp-Qwen3.8-Flash-Next-Q8_0.gguf}
EXPERTS=${3:-6G}
HERE=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$EVID"

if pgrep -f "model-runtime-oracle|build/splash serve-native" >/dev/null; then
  echo "another model process is running; refusing" > "$EVID/abort.txt"
  exit 75
fi

{
  echo "binary: $ROOT/build/engine-tests/model-runtime-oracle"
  echo "metallib: $ROOT/build/splash.metallib"
  echo "model_root: /tmp/qfn-mtp-prefill-check"
  echo "mtp: $MTP"
  echo "args: --mtp-decode-only --expert-memory $EXPERTS"
} > "$EVID/cmd.txt"
top -l 1 -n 0 | grep PhysMem > "$EVID/host-before.txt"
sysctl -n vm.swapusage > "$EVID/swap-before.txt"
ls -l "$MTP" > "$EVID/mtp-file.txt" 2>&1
shasum -a 256 "$MTP" > "$EVID/mtp-sha256.txt" 2>&1 || true

"$ROOT/build/engine-tests/model-runtime-oracle" \
  "$ROOT/build/splash.metallib" /tmp/qfn-mtp-prefill-check \
  --mtp-model "$MTP" --mtp-decode-only --expert-memory "$EXPERTS" \
  > "$EVID/oracle.log" 2>&1 &
PID=$!
echo "$PID" > "$EVID/pid.txt"

ruby "$HERE/phase_footprint.rb" "$PID" "$EVID/footprint.jsonl" 0.5 &
SAMPLER=$!

wait "$PID"
CODE=$?
kill "$SAMPLER" 2>/dev/null
wait "$SAMPLER" 2>/dev/null
echo "$CODE" > "$EVID/exit.txt"
top -l 1 -n 0 | grep PhysMem > "$EVID/host-after.txt"
sysctl -n vm.swapusage > "$EVID/swap-after.txt"
exit "$CODE"
