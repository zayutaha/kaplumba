# Offline row-aware cache simulator for spec/ideas-25tps/27-sim-row-ideas.
# Derived from spec/ideas-25tps/17-cache-policy-simulator/tools/sim17.rb (layer scope, LRU baseline is identical).
# usage: MODE=lru|trunc|admit|keep [K=] [J=] [ADMIT=none|tail] [PREC=1.0] [ACTIVE=8] [SABOTAGE=...] \
#        nice -n 19 ruby sim27.rb <routes.jsonl> [slots_per_layer=93]
# Input "routes" records: block (layer 0..47), phase, rows, selected[] = rows x 11 slots
#   (10 routed experts + 1 shared slot 512, dropped). Row 0 = pending token, rows 1..7 = drafts.
# Scope: one pool per layer of SLOTS entries (engine arena model). Only decode accesses are scored.
#
# Modes:
#   lru    baseline (must reproduce sim17 layer/LRU = 75.0%)
#   trunc  A: demand only rows < K of each decode verify block
#   admit  B: experts touched only by rows >= J are served but not cached (ADMIT=none)
#             or inserted at the LRU tail (ADMIT=tail)
#   keep   C: at eviction, prefer victims NOT in the next decode cycle's predicted set (PREC=1.0 oracle,
#             PREC=0.7 => predicted set = truth + false positives so precision = 0.7)
# ACTIVE: rows the live engine demands in decode (8 = trace as logged; 3 = sensitivity, see notes).
# SABOTAGE (for the AGENTS.md sec.3 check, must make the run fail or change): trunc_off | admit_all | keep_inverted
require "json"
require "set"

PATH = ARGV[0] or abort "usage: sim27.rb routes.jsonl [slots_per_layer]"
SLOTS = (ARGV[1] || 93).to_i
LAYERS = 48
STRIDE = 11
ROWS = 8
BYTES = 51153731584.0 / (LAYERS * 512)
MODE = ENV.fetch("MODE", "lru")
K = ENV.fetch("K", "8").to_i
J = ENV.fetch("J", "8").to_i
ADMIT = ENV.fetch("ADMIT", "none")
PREC = ENV.fetch("PREC", "1.0").to_f
ACTIVE = ENV.fetch("ACTIVE", "8").to_i
SABOTAGE = ENV["SABOTAGE"]
# Conditional acceptance of draft position i (i=1..7), missing positions from the spec (15/7/3%).
ACC = [0.90, 0.61, 0.35, 0.15, 0.07, 0.03, 0.03]

def tau_chain(rows)
  # committed tokens per cycle for a verify block of `rows` rows (pending + rows-1 drafts)
  t = 1.0; p = 1.0
  (1...rows).each { |i| p *= ACC[i - 1]; t += p }
  t
end

# ---- parse ----
recs = [] # [block, decode?, per_row_experts]
File.foreach(PATH) do |line|
  next unless line.start_with?('{"type":"routes"')
  r = JSON.parse(line)
  rows = r["rows"]; sel = r["selected"]
  abort "record size #{sel.size} != rows*#{STRIDE} (rows=#{rows})" unless sel.size == rows * STRIDE
  per = (0...rows).map do |i|
    base = i * STRIDE
    abort "row #{i} shared slot is #{sel[base + STRIDE - 1]}, expected 512" unless sel[base + STRIDE - 1] == 512
    sel[base, STRIDE - 1].select { |e| e.is_a?(Integer) && e >= 0 && e < 512 }.uniq
  end
  recs << [r["block"], r["phase"] == "decode", per]
end
cycles = recs.count { |b, dec, _| dec && b == 0 }

# ordered unique experts over the given row indices
def demand(per, rows)
  seen = {}; out = []
  rows.each { |i| per[i].each { |e| next if seen[e]; seen[e] = true; out << e } }
  out
end

def decode_rows(mode)
  act = [ACTIVE, ROWS].min
  act = [act, K].min if mode == "trunc" && SABOTAGE != "trunc_off"
  act
end

# ---- C: predicted next-cycle sets (per record, keys = layer*512+expert) ----
prot = Array.new(recs.size)
if MODE == "keep"
  rng = Random.new(27)
  last = {}
  (recs.size - 1).downto(0) do |i|
    b, dec, _ = recs[i]
    next unless dec
    if (j = last[b])
      nper = recs[j][2]
      t = demand(nper, (0...decode_rows(MODE)).to_a)
      set = Set.new(t.map { |e| b * 512 + e })
      if PREC < 1.0
        nf = (t.size * (1 - PREC) / PREC).round
        cand = (0...512).to_a - t
        cand.sample(nf, random: rng).each { |e| set << b * 512 + e }
      end
      prot[i] = set
    end
    last[b] = i
  end
end

# ---- cache ----
def victim_of(pool, prot)
  best_u = nil; best_us = nil; best_a = nil; best_as = nil; best_p = nil; best_ps = nil
  pool.each do |k, s|
    if best_as.nil? || s < best_as then best_a = k; best_as = s end
    if prot && prot.include?(k)
      if best_ps.nil? || s < best_ps then best_p = k; best_ps = s end
    else
      if best_us.nil? || s < best_us then best_u = k; best_us = s end
    end
  end
  if SABOTAGE == "keep_inverted" && prot
    return best_p || best_a
  end
  best_u || best_a
end

# mode: :normal | :tail | :noadmit ; returns [hit, inserted, protected_evicted, protected_skip_used]
def touch(pool, key, mode, prot, stamp)
  if pool.key?(key)
    pool[key] = stamp
    return [true, false, false, false]
  end
  return [false, false, false, false] if mode == :noadmit
  evicted_prot = false; used_prot = false
  if pool.size >= SLOTS
    victim = victim_of(pool, prot)
    used_prot = !prot.nil?
    if prot && prot.include?(victim)
      evicted_prot = pool.keys.any? { |k| !prot.include?(k) }
    end
    pool.delete(victim)
  end
  pool[key] = mode == :tail ? -stamp : stamp
  [false, true, evicted_prot, used_prot]
end

spec_path = (ADMIT == "tail" ? :tail : :noadmit)
spec_path = :normal if SABOTAGE == "admit_all"

pools = Hash.new { |h, b| h[b] = {} }
stamp = 0
hits = 0; misses = 0; scored = 0
spec_only = 0; spec_leaks = 0
prot_evict_viol = 0; prot_used = 0

recs.each_with_index do |(b, dec, per), i|
  pool = pools[b]
  if !dec
    demand(per, (0...per.size).to_a).each do |e|
      stamp += 1
      touch(pool, b * 512 + e, :normal, nil, stamp)
    end
    next
  end
  act = decode_rows(MODE)
  if MODE == "trunc" && K < ROWS
    # sabotage trunc_off skips the truncation; this invariant must catch it
    abort "TRUNC NOT APPLIED: act=#{act} expected=#{[ACTIVE, K].min}" unless act == [ACTIVE, K].min
  end
  pr = prot[i]
  if MODE == "admit" && J < act
    nkeys = demand(per, (0...J).to_a)
    nset = Set.new(nkeys)
    skeys = demand(per, (J...act).to_a).reject { |e| nset.include?(e) }
  else
    nkeys = demand(per, (0...act).to_a)
    skeys = []
  end
  spec_only += skeys.size
  nkeys.each do |e|
    stamp += 1
    hit, _, ev, used = touch(pool, b * 512 + e, :normal, pr, stamp)
    scored += 1; hit ? (hits += 1) : (misses += 1)
    prot_evict_viol += 1 if ev
    prot_used += 1 if used
  end
  skeys.each do |e|
    stamp += 1
    hit, ins, ev, used = touch(pool, b * 512 + e, spec_path, pr, stamp)
    spec_leaks += 1 if ins && ADMIT == "none"
    scored += 1; hit ? (hits += 1) : (misses += 1)
    prot_evict_viol += 1 if ev
    prot_used += 1 if used
  end
end

abort "SPEC ADMISSION LEAK: #{spec_leaks} speculative-only experts were inserted" if MODE == "admit" && ADMIT == "none" && spec_leaks > 0
abort "SPEC PATH NOT TAKEN: no speculative-only accesses" if MODE == "admit" && J < ROWS && spec_only == 0
abort "KEEP PATH NOT TAKEN: no protected-set evictions" if MODE == "keep" && prot_used == 0
abort "INVARIANT: protected expert evicted while an unprotected one existed (#{prot_evict_viol})" if prot_evict_viol > 0

tau = tau_chain(act_final = (MODE == "trunc" ? [ACTIVE, K].min : ACTIVE))
tau_base = tau_chain(ACTIVE)
mb_cycle = misses * BYTES / 1e6 / cycles
puts "mode\tK\tJ\tadmit\tprec\tactive\tsabotage\tslots\tscored_accesses\tmisses\thit_rate\tMB_per_decode_cycle\tcycles\ttau_chain_rows\ttau_chain"
puts format("%s\t%d\t%d\t%s\t%.2f\t%d\t%s\t%d\t%d\t%d\t%.4f\t%.1f\t%d\t%d\t%.4f",
            MODE, K, J, (MODE == "admit" ? ADMIT : "-"), PREC, ACTIVE, SABOTAGE || "-",
            SLOTS, scored, misses, hits.to_f / scored, mb_cycle, cycles, (MODE == "trunc" ? [ACTIVE, K].min : ACTIVE), tau)
$stderr.puts "spec_only_accesses=#{spec_only} spec_leaks=#{spec_leaks} prot_used=#{prot_used} tau_base=#{format('%.4f', tau_base)}"
