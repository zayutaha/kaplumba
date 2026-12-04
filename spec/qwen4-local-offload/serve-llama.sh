#!/bin/sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
llama_server=${QWEN4_LLAMA_SERVER:-"$HOME/.kaplumba/dev/llama.cpp-qwen4/build/bin/llama-server"}
guard=${QWEN4_GUARDED_COMMAND:-"$repo_root/target/release/examples/guarded-command"}
model_dir=${QWEN4_GGUF_DIR:-"$HOME/.kaplumba/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL"}
prefix=Qwen4-35B-A3B-UD-Q4_K_XL
shard1="$model_dir/$prefix-00001-of-00002.gguf"
shard2="$model_dir/$prefix-00002-of-00002.gguf"
port=${QWEN4_PORT:-19341}
context_size=${QWEN4_CONTEXT_SIZE:-16384}
batch_size=${QWEN4_BATCH_SIZE:-2048}
ubatch_size=${QWEN4_UBATCH_SIZE:-1024}
cache_mib=${QWEN4_EXPERT_CACHE_MIB:-0}
cpu_layers=${QWEN4_CPU_EXPERT_LAYERS:-32}
spec_type=${QWEN4_SPEC_TYPE:-draft-mtp}
spec_draft_n_max=${QWEN4_SPEC_DRAFT_N_MAX:-2}

if [ ! -x "$llama_server" ] || [ ! -x "$guard" ]; then
    echo "Build llama-server and cargo build --release -p kaplumba-memory-guard --example guarded-command" >&2
    exit 1
fi
for shard in "$shard1" "$shard2"; do
    if [ ! -s "$shard" ] || [ -e "$shard.aria2" ]; then
        echo "Qwen4 shard is missing or still downloading: $shard" >&2
        exit 1
    fi
done
if [ "$(stat -f %z "$shard1")" != 24719106144 ] || [ "$(stat -f %z "$shard2")" != 11520258240 ]; then
    echo "Qwen4 shard sizes do not match the pinned Q4 XL checkpoint" >&2
    exit 1
fi
if pgrep -x llama-server >/dev/null || pgrep -f '^.*/splash serve-native ' >/dev/null; then
    echo "Stop the running model before loading Qwen4" >&2
    exit 75
fi

if [ "$cpu_layers" = all ]; then
    set -- --cpu-moe
else
    set -- --n-cpu-moe "$cpu_layers"
fi

exec "$guard" 12000000000 "$llama_server" \
    -m "$shard1" --alias local/qwen4-35b-q4-xl \
    --host 127.0.0.1 --port "$port" --parallel 1 \
    --ctx-size "$context_size" --batch-size "$batch_size" --ubatch-size "$ubatch_size" \
    --cache-type-k bf16 --cache-type-v bf16 --flash-attn on \
    --load-mode mmap --lazy-mode on --no-repack --gpu-layers all --fit off \
    --moe-cache-mib "$cache_mib" --spec-type "$spec_type" \
    --spec-draft-n-max "$spec_draft_n_max" "$@"
