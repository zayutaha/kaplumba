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
if grep -q 'function warmPrefix(' "$tmp"; then patch -F0 "$tmp" <cache.patch; fi
node cache-test.cjs "$tmp"
if ! grep -q "return wideFindUrls(args" "$tmp"; then patch -F0 "$tmp" <providers.patch; fi
node providers.cjs "$tmp"
node -e 'const s=require("fs").readFileSync(process.argv[1],"utf8"); new Function(s.split("<script>\"use strict\";")[1].split("</script>")[0])' "$tmp"
cp deep-research.md "$skill"
mv "$tmp" "$page"
bin="$HOME/.kaplumba/bin"
dir="$bin/studio-prefix"
mkdir -p "$dir"
node builder.cjs "$page" "$dir/public.cjs"
cp warm.cjs gateway.sh "$dir/"
chmod +x "$dir/gateway.sh"
cp -p "$bin/splash-studio" "$backup/launcher"
if ! grep -q STUDIO_GATEWAY_EXEC "$backup/launcher"; then
  grep -q '^exec "$manager" "$@"' "$backup/launcher"
  sed '/^exec "$manager" "$@"/,$d' "$backup/launcher" >"$backup/new-launcher"
  printf 'export STUDIO_NODE="%s"\n' "$(command -v node)" >>"$backup/new-launcher"
  cat >>"$backup/new-launcher" <<'LAUNCH'
export STUDIO_GATEWAY_EXEC="${KAPLUMBA_STUDIO_PYTHON:-$HOME/.kaplumba/splash-runtime/.venv/bin/python}"
export KAPLUMBA_STUDIO_PYTHON="$HOME/.kaplumba/bin/studio-prefix/gateway.sh"
exec "$manager" "$@"
LAUNCH
  sh -n "$backup/new-launcher"
  chmod +x "$backup/new-launcher"
  mv "$backup/new-launcher" "$bin/splash-studio"
fi
