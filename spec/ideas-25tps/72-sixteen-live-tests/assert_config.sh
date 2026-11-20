#!/bin/sh
# MANDATORY guard for every live-test harness in spec 72.
# Usage: assert_config.sh <server.log>
# Hard-fails unless the engine log shows the STANDING 10.7 GB config:
#   "Routed experts stream from their files: 2362 slots ... in 4738 MiB."
# A 9200M/4464-slot/8940 MiB arena is the rejected ~15 GB config -> instant abort.
LOG="$1"
if [ -z "$LOG" ] || [ ! -f "$LOG" ]; then
  echo "GUARD FAIL: server log not found: $LOG" >&2; exit 1
fi
LINE=$(grep -m1 'Routed experts stream from their files:' "$LOG")
if [ -z "$LINE" ]; then
  echo "GUARD FAIL: no arena line in $LOG (server not ready?)" >&2; exit 1
fi
echo "GUARD: $LINE"
SLOTS=$(echo "$LINE" | sed -E 's/.*: ([0-9]+) slots.*/\1/')
MIB=$(echo "$LINE" | sed -E 's/.* in ([0-9]+) MiB.*/\1/')
if [ "$SLOTS" != "2362" ]; then
  echo "GUARD FAIL: expected 2362 slots (10.7 GB config), got $SLOTS — REJECTED CONFIG, ABORT" >&2; exit 1
fi
if [ "$MIB" -lt 4600 ] || [ "$MIB" -gt 4900 ]; then
  echo "GUARD FAIL: expected arena ~4738 MiB (10.7 GB config), got $MIB MiB — ABORT" >&2; exit 1
fi
echo "GUARD PASS: 10.7 GB config confirmed ($SLOTS slots, $MIB MiB arena)"
