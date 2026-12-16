#!/bin/sh
# SC117 T6: rebuilt dev engine (private wt-rebuild copy) with the splash-chat ~10 GB profile (s110 knobs).
# Env: SC117_ENGINE (source/build root), SC117_BINARY, SC117_EXPERT_MEMORY (4540M), SC117_PACKED=1, SC117_START_TIMEOUT (7200 s).
# Extra SPLASH_* overrides: set SC117_EXTRA="K=V K=V" (applied last); per arm: SC117_SET_K=V.
if [ "$2" = server.server ]; then
case "${3##*/}" in
  c4fb2c299e5014ddb6bcbc561f28940a3be44bc12e335beabb035e4f04867e9d|0cd8daa7d45efab27b8da52a27e9e8f0a352e636e5e033621e24199c20dceee1)
    selection="$3"
    shift 3
    ENGINE="${SC117_ENGINE:-$HOME/.kaplumba/jobs/qwen38-30tps/continuation/eng/src}"
    export PYTHONPATH="$ENGINE"
    export SPLASH_NATIVE_START_TIMEOUT="${SC117_START_TIMEOUT:-7200}"
    export SPLASH_TRACE_PIPELINES=1
    [ -n "${SC117_PACKED:-}" ] && export SPLASH_EXPERT_PACKED="$HOME/.kaplumba/models/.qwen38-sc117/packed/experts"
    export SPLASH_FORCE_LOAD=1
    export SPLASH_EXPERT_EXECUTION=overlap
    export SPLASH_WEIGHT_NOCACHE=0
    export SPLASH_MOE_TILE=staged
    export SPLASH_EXPERT_STAGING_LANES=1
    export SPLASH_EXPERT_ISOLATE_BLOCKS=0
    export SPLASH_EXPERT_READ_AHEAD=bounded:12
    export SPLASH_EXPERT_EARLY_AHEAD=0
    export SPLASH_EXPERT_PREFETCH_LIMIT=12
    export SPLASH_SSD_READERS=8
    export SPLASH_AHEAD_READERS=6
    export SPLASH_EXPERT_DEFER_AHEAD_WAIT=1
    export SPLASH_EXPERT_CACHE_POLICY=lrfu
    export SPLASH_EXPERT_LRFU_HALF_LIFE=2048
    export SPLASH_EXPERT_READ_CACHE=1
    export SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded
    export SPLASH_DRAFT_MATCH_SAMPLER=1
    export SPLASH_DRAFT_MATCH_PENALTIES=2
    export SPLASH_VERIFY_ADAPTIVE_SAMPLED=1
    export SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1
    export SPLASH_VERIFY_PRIOR=calibrated
    export SPLASH_KEEP_LANE=1
    export SPLASH_IDLE_REPLAY=1
    export SPLASH_LOOKAHEAD_PARTIAL=1
    export SPLASH_LOOKAHEAD_REUSE_DOWN=1
    export SPLASH_PREFILL_SLOT_MARGIN=8
    export SPLASH_WARMUP_ALLOC_ONLY=1
    export SPLASH_SKIP_COMPOSITE_WARMUP=1
    export SPLASH_EXPERT_FLOOR_LANES=1
    export SPLASH_STREAM_ALL_BLOCKS=1
    export SPLASH_DRAFT_TEMP_SCALE=1.2
    export SPLASH_DRAFT_Q8=1
    export SPLASH_MLOCK=1
    export SPLASH_DRAFT_CODEBOOK_INT8=1
    export SPLASH_READER_SPIN_US=200
    export SPLASH_PLE_NOCACHE=1
    export SPLASH_PLE_VERIFY_TRIM=1
    export SPLASH_PREPARE_GEN_STAMP=1
    export SPLASH_PROJ_OVERLAP=1
    export SPLASH_PACKED_MERGE=0
    export SPLASH_LOOKAHEAD_CHAIN_MOE=0
    export SPLASH_EXPERT_SLOTS_BY_LAYOUT=586,275,694,155,319,80,80
    export SPLASH_EXPERT_TOKEN_TABLE=1
    export SPLASH_VERIFY_SAMPLED_MAX_ROWS=8
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --model) model="$2";;
        --port) port="$2";;
        --kv-format) kv="$2";;
        --max-context) ctx="$2";;
        --max-memory) mem="$2";;
        --binary|--verify-rows|--max-cache-disk|--expert-memory|--max-concurrent-requests|--idle-release) ;;
        *) echo "Unexpected Studio flag $1" >&2; exit 2;;
      esac
      shift 2
    done
    for _x in ${SC117_EXTRA:-}; do export "$_x"; done
    # per-arm overrides: SC117_SET_<KEY>=VAL exports KEY=VAL last (harness arm env "Q4X=HASH:SC117_SET_SPLASH_X=1")
    for _x in $(env | grep '^SC117_SET_'); do export "${_x#SC117_SET_}"; done
    exec "$HOME/.kaplumba/splash-runtime/.venv/bin/python" -m server.server "$selection" --model "$model" --port "$port" --binary "${SC117_BINARY:-$ENGINE/build/splash}" --max-memory "$mem" --expert-memory "${SC117_EXPERT_MEMORY:-4540M}" --ple-memory 25165824 --max-context "$ctx" --kv-format "$kv" --state-format fp32 --verify-rows "${SC117_VERIFY_ROWS:-auto}" --idle-release off
    ;;
esac
fi
#!/bin/sh
if [ "$2" = server.server ] && [ "$3" = "$HOME/.kaplumba/studio-runtime/inkling-unbound-model" ]; then
  set -- "$@" --chat-template-file "$HOME/.kaplumba/studio-runtime/studio-inkling.jinja"
fi
exec "$HOME/.kaplumba/splash-runtime/.venv/bin/python" "$@"
