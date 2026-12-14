#!/bin/sh
set -eu
cd "$(dirname "$0")"
base="${1:-$HOME/.kaplumba/models/qwen38-sc117}"
while read -r path size hash revision; do
  file="$base/$path"
  test "$(stat -f %z "$file")" = "$size" || { echo "Incorrect length $path" >&2; exit 1; }
  printf '%s  %s\n' "$hash" "$file" | shasum -a 256 -c -
done <files.list
