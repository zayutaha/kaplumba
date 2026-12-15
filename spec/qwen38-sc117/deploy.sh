#!/bin/sh
set -eu
cd "$(dirname "$0")"
k="$HOME/.kaplumba"
src="$k/jobs/qwen38-30tps/continuation/eng/src"
dst="$k/bin/sc117-t6"
launcher="$k/studio-runtime/python/bin/python3"
sh -n studio.sh
mkdir -p "$dst/build"
for f in splash splash.metallib host-step.metallib; do
  cp -p "$src/build/$f" "$dst/build/$f"
  cmp "$src/build/$f" "$dst/build/$f"
done
for f in server install; do
  rsync -a --exclude __pycache__ "$src/$f/" "$dst/$f/"
done
test -e "$launcher.before-t6" || cp -p "$launcher" "$launcher.before-t6"
install -m 755 studio.sh "$launcher.new"
mv "$launcher.new" "$launcher"
