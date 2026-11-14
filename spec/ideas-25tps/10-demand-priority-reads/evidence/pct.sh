#!/bin/bash
# usage: pct.sh <decode-only file of "wall_ns queue_ns ahead_wait_ns" lines>
f="$1"
sort -n -k1,1 "$f" | awk '{w[NR]=$1; q+=$2; a+=$3; if ($3>0) nz++} END{n=NR; printf "n=%d wall p50=%.0fus p90=%.0fus p99=%.0fus | mean_queue=%.0fus mean_ahead_wait=%.0fus stages_with_ahead_wait=%d\n", n, w[int(n*0.5)]/1000, w[int(n*0.9)]/1000, w[int(n*0.99)]/1000, q/n/1000, a/n/1000, nz}'
