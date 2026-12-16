#!/bin/sh
# SC117 on Studio's stock engine (splash 1.7.3), ~10 GB profile: Studio's own flags except expert/PLE memory.
# Used only via sc117_bench.py --python, or installed if stack-s110 stays unusable. EXPERT_MEMORY overrides 4540M.
if [ "$2" = server.server ]; then
case "${3##*/}" in
  c4fb2c299e5014ddb6bcbc561f28940a3be44bc12e335beabb035e4f04867e9d|0cd8daa7d45efab27b8da52a27e9e8f0a352e636e5e033621e24199c20dceee1)
    selection="$3"; shift 3
    out=""
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --binary) ;;
        --verify-rows) out="$out $1 ${SC117_VERIFY_ROWS:-$2}";;
        --model|--port|--max-memory|--max-context|--kv-format|--max-cache-disk|--max-concurrent-requests|--idle-release)
          out="$out $1 $2";;
        --expert-memory) ;;
        *) echo "Unexpected Studio flag $1" >&2; exit 2;;
      esac
      shift 2
    done
    # shellcheck disable=SC2086
    export PYTHONPATH="$HOME/.kaplumba/studio-runtime"
    exec "$HOME/.kaplumba/splash-runtime/.venv/bin/python" -m server.server "$selection" $out --binary "$HOME/.kaplumba/studio-runtime/engine/splash" --expert-memory "${SC117_EXPERT_MEMORY:-4540M}" --ple-memory 25165824
    ;;
esac
fi
exec "$HOME/.kaplumba/studio-runtime/python/bin/python3" "$@"
