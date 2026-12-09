#!/bin/bash
set -euo pipefail
RUN="$HOME/.kaplumba/work/deep-search-run"
mkdir -p "$RUN"
rm -rf "$RUN/server"
cp -R "$HOME/.kaplumba/bin/stack-s93/root/server" "$RUN/server"
cp -R "$(cd "$(dirname "$0")/../work/server" && pwd)/." "$RUN/server/"
echo $$ > "$RUN/gateway.pid"
exec env PYTHONPATH="$RUN" "$HOME/.kaplumba/splash-runtime/.venv/bin/python" -m server.studio_gateway --backend http://127.0.0.1:9321 --backend-kind splash --port 18841 --test-mode --search-faults "$(cd "$(dirname "$0")/.." && pwd)/battery/faults.jsonl"
