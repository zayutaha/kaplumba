#!/bin/bash
# V1: ABAB, prod (auto) vs fixed3, 4 pairs. Each run retries the lock itself (r42_run.py: exit 75 -> retry 30 s).
D=~/.kaplumba/scratch/r42-verify
P=18933
run() {
  for try in 1 2 3 4 5 6 7 8 9 10; do
    out=$(python3 -I $D/r42_run.py "$@" 2>&1); echo "$out" | tail -2
    echo "$out" | grep -q "^RUN " && return 0
    echo "retry $try for $1 after: $(echo "$out" | tail -1)"; sleep 60
  done
}
for p in 1 2 3 4; do
  run a$p $P auto
  run b$p $P fixed3
done
echo ABAB_DONE
