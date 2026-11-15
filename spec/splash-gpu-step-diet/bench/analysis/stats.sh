#!/bin/bash
# usage: stats.sh <cmds.tsv>
# Per-decode-cycle phase table (ms). Row 1 (first decode cycle: its gap spans the prefill) is excluded
# from the per-cycle stats and reported separately. Cycle wall = difference of consecutive finalize_end stamps.
F="$1"; T=$(mktemp -d)
awk -F'\t' -v T="$T" '
$2==1 {
  i++
  if (i == 1) { first_wall = $3 + $4 + $13; first_gap = $3; first_span = $4; prev_fin = $18; next }
  w = $18 - prev_fin; prev_fin = $18
  print w > (T "/wall"); print $3 > (T "/gap"); print $4 > (T "/span"); print $5 > (T "/cgpu")
  print $7 > (T "/rd"); print $10 > (T "/pick"); print $11 > (T "/work"); print $12 > (T "/sig"); print $13 > (T "/fin")
  print $19 > (T "/spin"); print $20 > (T "/hwait"); print $15 > (T "/tok"); print $16 > (T "/acc"); print $17 > (T "/ver")
}
END { print i > (T "/n"); printf "%.3f\t%.3f\t%.3f\n", first_wall, first_gap, first_span > (T "/first") }' "$F"
echo "decode_cycles $(cat "$T/n") (first cycle excluded from stats; first-cycle wall/gap/span ms: $(cat "$T/first"))"
for c in wall gap span cgpu rd pick work sig fin spin hwait tok acc ver; do
  sort -g "$T/$c" > "$T/$c.s"
  awk -v name="$c" '
    { v[NR]=$1; s+=$1 }
    END {
      p10 = v[int(0.10*(NR-1))+1]; p90 = v[int(0.90*(NR-1))+1]
      med = (NR%2) ? v[(NR+1)/2] : (v[NR/2]+v[NR/2+1])/2
      printf "%-6s sum %10.1f  mean %8.3f  median %8.3f  p10 %8.3f  p90 %8.3f\n", name, s, s/NR, med, p10, p90
    }' "$T/$c.s"
done
rm -rf "$T"
