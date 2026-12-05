#!/bin/bash
# Phase 3 (R7 first, then R5, then R3 paired). Every live request goes through run_locked_py.sh (shared lock).
# Progress: data/r7.jsonl, data/extra.jsonl, data/phase3.log. Sentinel: data/PHASE3_DONE
DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$DIR"
L="./run_locked_py.sh"; SCR=/private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/b643ce9a-08df-48a0-9d5a-a64b857dc000/scratchpad/imgs
echo "=== (a) long prompts $(date +%H:%M:%S)"
for n in 1 2 3; do $L extra2.py prefill 1000 cold; $L extra2.py prefill 1000 warm; done
for n in 1 2; do $L extra2.py prefill 4000 cold; $L extra2.py prefill 4000 warm; done
for n in 1 2; do $L extra2.py prefill 8000 cold; $L extra2.py prefill 8000 warm; done
$L extra2.py prefill 16000 cold; $L extra2.py prefill 16000 warm
$L extra2.py prefill 32000 cold; $L extra2.py prefill 32000 warm
echo "=== (c) image chat $(date +%H:%M:%S)"
$L extra2.py imgchat ~/Downloads/IMG_8663.JPG first
$L extra2.py imgchat ~/Downloads/IMG_8663.JPG rest
echo "=== (b)/(d) image resolution sweep $(date +%H:%M:%S)"
for f in none:text-only $SCR/s256.jpg:256 $SCR/s512.jpg:512 $SCR/s1024.jpg:1024 $SCR/s2048.jpg:2048 $SCR/orig.jpg:original; do
  p=${f%%:*}; l=${f##*:}; $L extra2.py imgres "$p" "$l"; done
echo "=== (R5) LAN $(date +%H:%M:%S)"
N=3 $L extra.py lan
echo "=== (R3) paired $(date +%H:%M:%S)"
for b in effort_change date_change purge_switch; do :; done
echo PHASE3DONE; touch data/PHASE3_DONE
