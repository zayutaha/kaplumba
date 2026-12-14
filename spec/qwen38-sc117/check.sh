#!/bin/bash
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$(dirname "$0")"
mkdir -p "$tmp/spec/q" "$tmp/bin" "$tmp/.kaplumba/models/qwen38-sc117"
cp verify.sh "$tmp/spec/q/"
sed '/^while kill /d' run.sh >"$tmp/spec/q/run.sh"
for name in a b c d; do
 printf abc >"$tmp/.kaplumba/models/qwen38-sc117/$name"
 echo "$name 3 $(printf abc|shasum -a 256|cut -d' ' -f1) revision" >> "$tmp/spec/q/files.list"
done
echo '#!/bin/sh
echo luna >> "$QWEN_JOB/calls"' > "$tmp/bin/python3"
echo '#!/bin/sh
echo opus >> "$QWEN_JOB/calls"
echo report > "$QWEN_JOB/REPORT.md"' > "$tmp/bin/claude"
chmod +x "$tmp"/bin/*
export PATH="$tmp/bin:$PATH" HOME="$tmp" QWEN_JOB="$tmp/job"
mkdir "$QWEN_JOB"
bash "$tmp/spec/q/run.sh" >/dev/null
if bash "$tmp/spec/q/run.sh" 2>/dev/null; then exit 1; fi
test "$(cat "$QWEN_JOB/calls")" = "$(printf 'luna\nopus')"
export QWEN_JOB="$tmp/bad"
mkdir "$QWEN_JOB"
printf xyz >"$tmp/.kaplumba/models/qwen38-sc117/b"
if bash "$tmp/spec/q/run.sh" >/dev/null 2>&1; then echo 'Corrupt download dispatched'; exit 1; fi
test ! -e "$QWEN_JOB/calls"
echo 'Dispatch order, duplicate and corruption checks passed'
