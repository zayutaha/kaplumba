# usage: awk -v from=<first line> -v to=<last line> -f cmds.awk server.log > cmds.tsv
# One row per Metal command inside [from,to]. decode=1 when a TAIL finalize_end follows its cmd_done.
function kv(s, key,   m) { if (match(s, key "=[-0-9.]+")) return substr(s, RSTART + length(key) + 1, RLENGTH - length(key) - 1); return 0 }
function emit() {
  if (!open) return
  printf "%d\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.0f\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%d\t%d\t%d\t%.6f\t%.3f\t%.3f\n",
    n, dec, gap, span, cgpu, cwall, rdms, rdbytes, blkn, blkpick, blkwork, blksig, finms, 0, com, acc, ver, fin_end_ms, spin, hwait
  n++
}
NR < from || NR > to { next }
/^SPIN / { if (open) { spin += kv($0, "spin_ms"); hwait += kv($0, "host_wait_ms") } next }
/^TAIL gap_ms=/ { pgap = kv($0, "gap_ms"); next }
/^TAIL submit / { emit(); open = 1; dec = 0; sub_ts = $3; gap = pgap; pgap = 0; span = 0; cgpu = 0; cwall = 0; rdms = 0; rdbytes = 0; blkn = 0; blkpick = 0; blkwork = 0; blksig = 0; finms = 0; com = 0; acc = 0; ver = 0; fin_end_ms = 0; spin = 0; hwait = 0; next }
/^RD / { if (open) { rdms += kv($0, "read_ms"); rdbytes += kv($0, "demand_bytes") } next }
/^BLK / { if (open && kv($0, "valid") == 1) { blkn++; p = kv($0, "pickup_lat_ms"); s = kv($0, "signal_lat_ms"); blkpick += (p > 0 ? p : 0); blkwork += kv($0, "work_ms"); blksig += (s > 0 ? s : 0) } next }
/^CMD / { cgpu = kv($0, "gpu_ms"); cwall = kv($0, "wall_ms"); next }
/^TAIL cmd_done/ { if (open) span = ($3 - sub_ts) / 1e6; next }
/^CYC / { if (open) { com = kv($0, "committed"); acc = kv($0, "accepted"); ver = kv($0, "verify_rows") } next }
/^TAIL finalize_ms=/ { if (open) { split($0, f, " "); split(f[2], q, "="); finms = q[2] } next }
/^TAIL finalize_end/ { if (open) { dec = 1; fin_end_ms = $3 / 1e6 } next }
END { emit() }
