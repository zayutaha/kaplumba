#!/bin/sh
# usage: fp.sh <outdir> <binary> [ttft args]; samples phys_footprint(_peak) bytes of OUR binary's serve-native every 6 s, 40 s after start
out=$1; bin=$2; shift 2; mkdir -p $out
( sleep 40; while :; do for p in $(pgrep -f "$bin serve-native"); do footprint -p $p -f bytes 2>/dev/null | egrep "^ *phys_footprint" | tr '\n' ' '; echo; done; sleep 6; done > $out.fp ) &
W=$!
python3 -u $(dirname $0)/ttft.py $out 18991 130,500 1 --bin $bin "$@" > $out.out 2>&1
kill $W
