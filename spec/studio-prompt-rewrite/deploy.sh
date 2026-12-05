#!/bin/sh
# spec/studio-prompt-rewrite T10: copy the changed Studio files to the live server, with a backup.
# Copies ONLY the files below (live studio-assets images are newer than the tracked ones; never sync the folder).
#   sh spec/studio-prompt-rewrite/deploy.sh            # deploy
#   sh spec/studio-prompt-rewrite/deploy.sh --rollback <backup dir>
set -eu
L="$HOME/.kaplumba/bin/stack-s93/root/server"
W="$(cd "$(dirname "$0")/../studio-rich-components/work" && pwd)"
FILES="studio.html studio_tools.py studio-assets/models.json skills/charts/SKILL.md skills/diagrams/SKILL.md skills/svg-drawing/SKILL.md skills/web-research/SKILL.md"
GONE="skills/structured-guides skills/code-tools"

if [ "${1:-}" = "--rollback" ]; then
    B="$2"; [ -d "$B" ] || { echo "no backup $B" >&2; exit 1; }
    for f in $FILES; do cp -p "$B/$f" "$L/$f"; done
    for d in $GONE; do rm -rf "$L/$d"; cp -Rp "$B/$d" "$L/$d"; done
    echo "rolled back from $B"; exit 0
fi

B="$HOME/.kaplumba/bin/stack-s93/backup-prompt-rewrite-$(date +%Y%m%d-%H%M%S)"
for f in $FILES; do mkdir -p "$B/$(dirname "$f")"; cp -p "$L/$f" "$B/$f"; done
for d in $GONE; do [ -d "$L/$d" ] && { mkdir -p "$B/skills"; cp -Rp "$L/$d" "$B/$d"; }; done
for f in $FILES; do cp "$W/$f" "$L/$f"; done
for d in $GONE; do rm -rf "$L/$d"; done
for f in $FILES; do cmp -s "$W/$f" "$L/$f" || { echo "copy mismatch $f" >&2; exit 1; }; done
echo "deployed; backup: $B"
