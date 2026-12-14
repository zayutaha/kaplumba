#!/bin/sh
if [ "$2" = server.server ]; then
case "${3##*/}" in
  SELECTIONS)
    selection="$3"
    shift 3
    export PYTHONPATH="$HOME/.kaplumba/bin/stack-s93/root"
    SETTINGS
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
    exec "$HOME/.kaplumba/splash-runtime/.venv/bin/python" -m server.server "$selection" --model "$model" --port "$port" --binary "$HOME/.kaplumba/bin/stack-s110/splash" --max-memory "$mem" --expert-memory 4540M --ple-memory 25165824 --max-context "$ctx" --kv-format "$kv" --state-format fp32 --verify-rows auto --idle-release off
    ;;
esac
fi
