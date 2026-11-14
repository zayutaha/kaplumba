#!/bin/bash
# Regenerates evidence/results.tsv. Offline only; no model, no engine build.
# usage: nice -n 19 bash tools/run_all.sh
set -u
cd "$(dirname "$0")"
T=~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl
OUT=../evidence/results.tsv
RAW=$(mktemp)
run() { # label, env assignments...
  local label="$1"; shift
  nice -n 19 env "$@" ruby sim27.rb "$T" 93 2>/dev/null | tail -1 | sed "s/^/$label\t/" >> "$RAW"
}
for A in 8 3; do
  run "S${A}:lru" MODE=lru ACTIVE=$A
  for K in 7 6 5 4 3 2; do run "S${A}:A_trunc_K$K" MODE=trunc K=$K ACTIVE=$A; done
  for ad in none tail; do for J in 4 3 2; do
    [ $A = 3 ] && [ $J -ge 3 ] && continue
    run "S${A}:B_admit_${ad}_J$J" MODE=admit J=$J ADMIT=$ad ACTIVE=$A
  done; done
  for P in 1.0 0.7; do run "S${A}:C_keep_prec$P" MODE=keep PREC=$P ACTIVE=$A; done
done
# Columns: scenario, label, mode, K, J, admit, prec, active, sabotage, slots, scored, misses, hit, MB_cycle, cycles, tau_rows, tau_chain
# Derived: MB_ratio vs scenario LRU; tau_cal = tau_chain * 2.46 / tau_chain(base rows);
#   spec formula: cycle = 50ms*ratio + 50ms, tg/s = tau_cal/cycle (base shown as 24.6, not 17.7);
#   calibrated: cycle = 50ms*ratio + O, O chosen so the LRU base gives 17.7 tg/s.
ruby -e '
rows = File.readlines(ARGV[0]).map { |l| l.chomp.split("\t") }
# raw columns: 0 label, 1 mode, 2 K, 3 J, 4 admit, 5 prec, 6 active, 7 sabotage, 8 slots, 9 scored,
#              10 misses, 11 hit, 12 MB_cycle, 13 cycles, 14 tau_rows, 15 tau_chain
base = {}
rows.each { |r| base[r[0].split(":")[0]] = r if r[1] == "lru" }
puts ["scenario", "config", "K", "J", "admit", "prec", "active", "hit_rate", "MB_per_decode_cycle",
      "MB_ratio_vs_lru", "tau_chain", "tau_cal", "MB_per_token", "tgs_spec_formula", "delta_spec_pct",
      "tgs_calibrated", "delta_cal_pct"].join("\t")
o_cal = 2.46 / 17.7 - 0.050
base_spec = 2.46 / 0.100
base_cal = 2.46 / (0.050 + o_cal)
rows.each do |r|
  sc = r[0].split(":")[0]; b = base[sc]
  ratio = r[12].to_f / b[12].to_f
  tau_cal = r[15].to_f * 2.46 / b[15].to_f
  tgs_spec = tau_cal / (0.050 * ratio + 0.050)
  tgs_cal = tau_cal / (0.050 * ratio + o_cal)
  puts [r[0], r[1].to_s, r[2], r[3], r[4], r[5], r[6], format("%.4f", r[11].to_f),
        format("%.1f", r[12].to_f), format("%.4f", ratio), format("%.4f", r[15].to_f),
        format("%.4f", tau_cal), format("%.1f", r[12].to_f / 2.46), format("%.2f", tgs_spec),
        format("%+.1f", 100 * (tgs_spec / base_spec - 1)), format("%.2f", tgs_cal),
        format("%+.1f", 100 * (tgs_cal / base_cal - 1))].join("\t")
end
' "$RAW" > "$OUT"
rm -f "$RAW"
cat "$OUT"
