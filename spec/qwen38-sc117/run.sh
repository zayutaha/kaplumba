#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
job=${QWEN_JOB:?}
base="$HOME/.kaplumba/models/qwen38-sc117"
state(){ printf '%s %s\n' "$(date -u)" "$*" | tee "$job/status.tmp"; mv "$job/status.tmp" "$job/status"; }
trap 'state "Failed on line $LINENO. Check run.log and opus.log."' ERR
mkdir "$job/started"
state "Downloading. No model calls."
# Let original transfers and their checksum processes finish. Resume only abandoned files.
while kill -0 93044 2>/dev/null || kill -0 93046 2>/dev/null || kill -0 93051 2>/dev/null || kill -0 93052 2>/dev/null; do sleep 20; done
while read -r path bytes sha rev; do
 file="$base/$path"
 if [ -f "$file" ]; then continue; fi
 case "$path" in
   IQ3_S/*) repo=SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF ;;
   *) repo=incoai/Qwen3.8-Flash-Next-DFlash2-GGUF ;;
 esac
 if [ ! -f "$file.part" ] || [ "$(stat -f %z "$file.part")" -lt "$bytes" ]; then
   curl -fLsS --retry 12 --retry-all-errors -C - "https://huggingface.co/$repo/resolve/$rev/$path" -o "$file.part"
 fi
 printf '%s  %s\n' "$sha" "$file.part" | shasum -a 256 -c -
 mv "$file.part" "$file"
done <files.list
state "Verifying all four files."
sh verify.sh "$base" >"$job/verified"
test "$(grep -c ': OK$' "$job/verified")" = 4
state "Verified. Luna handoff."
cd ../..
export CARGO_TARGET_DIR="$job/luna/target"
printf 'Read spec/qwen38-sc117 T1b and T4. Audit the completed download handoff from %s/verified and files.list. Write a short result in out/handoff.md. No model loads, live edits, external hardware, agents, commits or further waiting. Opus dispatch is automatic.\n' "$job" >"$job/luna-task"
if ! python3 spec/ideas-25tps/bench_common/cxjob.py run --name sc117-handoff --worker codex --dir "$job/luna" --task "$job/luna-task" --timeout 300; then
 echo 'Luna unavailable. Opus must review the verification record directly.'
fi
state "Opus medium running. See opus.log."
export CARGO_TARGET_DIR="$job/opus/target"
mkdir "$job/dispatched"
claude -p --model opus --effort medium --permission-mode acceptEdits --allowedTools 'Bash,Read,Write,Edit,Glob,Grep,Agent,Task' --output-format stream-json --verbose -- "You are the delegated coordinator. Execute spec/qwen38-sc117/plan.md, tasks.md and spec.md in this worktree on this Mac only. Job directory $job. Read verified and luna/out/handoff.md if present. T4 trigger is running. No separate external hardware. Follow the confirmed worker order. Use separate worktrees. Keep logs and write REPORT.md in job directory. Finish implementation, live tests and restoration." >"$job/opus.log" 2>&1
test -s "$job/REPORT.md"
state "Opus finished. Review REPORT.md for actual gates and restoration."
