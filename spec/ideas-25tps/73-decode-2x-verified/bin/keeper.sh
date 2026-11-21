#!/bin/bash
# spec 73 keeper mode. Usage: keeper.sh start <session> <wave> | status <wave> | stop <session>
set -u
SPEC="$(cd "$(dirname "$0")/.." && pwd)"; W="$SPEC/work"; REPO="$(cd "$SPEC/../../.." && pwd)"
case "$1" in
  start)
    S=$2; WAVE=$3; PART=${4:-}
    tmux kill-session -t "$S" 2>/dev/null
    tmux new-session -d -s "$S" -x 200 -y 50 -c "$REPO" \
      "sandbox-exec -D JOBDIR=$W -f $SPEC/bin/math.sb env OPENCODE_CONFIG=$SPEC/bin/opencode-hy4.json opencode --standalone --auto"
    sleep 15
    tmux send-keys -t "$S" -l "Read $W/$WAVE/DISPATCH$PART.md and follow it exactly. You are the keeper: delegate every task to a parallel subagent with your task tool, never do a task yourself, and keep going until DONE$PART.md says WAVE COMPLETE."
    sleep 1; tmux send-keys -t "$S" Enter; echo "started $S on $WAVE" ;;
  status)
    WAVE=$2; n=$(grep -c '^| w' "$W/$WAVE/DISPATCH.md"); d=$(find "$W/$WAVE" -maxdepth 1 -name '*.md' -size +200c ! -name DISPATCH.md ! -name DONE.md | wc -l | tr -d ' ')
    echo "$WAVE: $d/$n reports >200B; DONE.md tail: $(tail -1 "$W/$WAVE/DONE.md" 2>/dev/null)" ;;
  stop) tmux kill-session -t "$2" ;;
esac
