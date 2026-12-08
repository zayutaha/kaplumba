#!/bin/bash
set -euo pipefail
RUN="$HOME/.kaplumba/work/deep-search-run"
if [ -f "$RUN/gateway.pid" ]; then kill "$(cat "$RUN/gateway.pid")" 2>/dev/null || true; rm -f "$RUN/gateway.pid"; fi
