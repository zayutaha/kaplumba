#!/bin/bash
# Usage: run_locked_py.sh SCRIPT.py ARGS...   runs one spec-local probe under the shared live lock (<2 min hold)
LOCK="$HOME/.kaplumba/jobs/studio-live.lock"
DIR="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="$1"; shift
got=""
for try in $(seq 1 60); do
  if shlock -f "$LOCK" -p $$; then got=1; break; fi
  echo "lock busy (try $try), waiting 20 s" >&2; sleep 20
done
[ -z "$got" ] && { echo "LOCK STILL BUSY; not run: $SCRIPT $*" >&2; exit 75; }
trap 'rm -f "$LOCK"' EXIT
perl -e 'alarm 118; exec @ARGV' python3 -I "$DIR/$SCRIPT" "$@"
rc=$?; rm -f "$LOCK"; exit $rc
