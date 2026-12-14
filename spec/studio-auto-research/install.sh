#!/bin/sh
set -eu
cd "$(dirname "$0")"
root="$HOME/.kaplumba/bin/stack-s93/root/server"
page="$root/studio.html"
skill="$root/skills/deep-research/SKILL.md"
backup=$(mktemp -d "$HOME/.kaplumba/studio-backup.XXXXXX")
echo "Backup $backup"
cp "$page" "$backup/studio.html"
cp "$skill" "$backup/SKILL.md"
tmp="$backup/new.html"
cp "$page" "$tmp"
if grep -q deepSearchPill "$tmp"; then patch -F0 "$tmp" <research.patch; fi
node test.cjs "$tmp"
node -e 'const s=require("fs").readFileSync(process.argv[1],"utf8"); new Function(s.split("<script>\"use strict\";")[1].split("</script>")[0])' "$tmp"
cp deep-research.md "$skill"
mv "$tmp" "$page"
