#!/bin/bash
# Usage: run_locked.sh BATCH_NAME   (one batch = at most 3 live requests; lock held < 2 min)
# Takes ~/.kaplumba/jobs/studio-live.lock, retries every 20 s (max 12 tries), removes it on exit.
LOCK="$HOME/.kaplumba/jobs/studio-live.lock"
DIR="$(cd "$(dirname "$0")" && pwd)"
got=""
for try in $(seq 1 60); do
  if shlock -f "$LOCK" -p $$; then got=1; break; fi
  echo "lock busy (try $try), waiting 20 s" >&2
  sleep 20
done
[ -z "$got" ] && { echo "LOCK STILL BUSY; batch $1 not run" >&2; exit 75; }
trap 'rm -f "$LOCK"' EXIT
perl -e 'alarm 118; exec @ARGV' python3 -I "$DIR/harness.py" "$1"
rc=$?
rm -f "$LOCK"
exit $rc
