# Offline per-layer slot reallocation sim for spec/ideas-25tps/28-per-layer-slots.
# usage: nice -n 19 ruby sim28.rb <routes.jsonl> [slots_per_layer=93]
# Derived from spec/ideas-25tps/17-cache-policy-simulator/tools/sim17.rb (same parse and scoring rules):
#   - demand unit = one "routes" record per (block=layer, phase); experts < 512, de-duplicated per record;
#   - prefill accesses warm the per-layer cache unscored; only decode accesses are scored;
#   - every layer is an independent LRU pool, so the LRU state of layer l depends only on its own
#     sequence and its own capacity C_l.
# T1: exact LRU miss curves for every layer and every capacity 40..160 in ONE pass, using
#     reuse (stack) distance: an access hits in a C-slot LRU iff its distinct-key reuse distance d < C.
#     Distances are computed over the full per-layer sequence (prefill included), so the curve
#     for decode cycles in any half is exact for that half.
require "json"

class BIT # Fenwick tree over access positions, counts live last-access markers
  def initialize(n); @n = n; @t = Array.new(n + 1, 0); end
  def add(i, v); i += 1; while i <= @n; @t[i] += v; i += i & -i; end; end
  def prefix(i) # sum of markers at positions 0..i
    s = 0; i += 1
    while i > 0; s += @t[i]; i -= i & -i; end
    s
  end
end

PATH = ARGV[0] or abort "usage: sim28.rb routes.jsonl [slots_per_layer=93]"
BASE = (ARGV[1] || 93).to_i
LAYERS = 48
MIN_C = 40
MAX_C = 160
FAR = MAX_C + 1 # reuse distance bucket for "d >= 161 or never seen": a miss at every C <= 160
BYTES = 51153731584.0 / (LAYERS * 512) # bytes per (layer, expert), as in sim17

# ---- parse: per layer, sequence of [key, cyc]; cyc = decode cycle index, -1 = prefill (warm only) ----
seqs = Array.new(LAYERS) { [] }
cycles = -1
dec_per_block = Array.new(LAYERS, 0)
order_ok = true
decode_seen = 0
File.foreach(PATH) do |line|
  next unless line.start_with?('{"type":"routes"')
  r = JSON.parse(line)
  b = r["block"]; dec = r["phase"] == "decode"
  if dec
    # records of one decode cycle arrive in block order 0..47; check it so cycle splitting is valid
    order_ok &&= (b == decode_seen % LAYERS)
    decode_seen += 1
    cycles += 1 if b == 0
    dec_per_block[b] += 1
  end
  cyc = dec ? cycles : -1
  ex = (r["selected"] || []).select { |e| e.is_a?(Integer) && e >= 0 && e < 512 }.uniq
  ex.each { |e| seqs[b] << [e, cyc] }
end
H = cycles + 1 # number of decode cycles
abort "decode records are not in block order 0..47 per cycle" unless order_ok
abort "uneven decode records per block" unless dec_per_block.uniq.size == 1
$stderr.puts "decode_cycles=#{H} accesses_per_layer(min,max)=#{seqs.map(&:size).minmax} order_ok=#{order_ok}"

# ---- stack distances per layer -> histogram per (half, layer, bucket) ----
# half 0 = train (cyc < H/2), half 1 = eval (cyc >= H/2). Only scored (cyc >= 0) accesses are counted.
SPLIT = H / 2
hist = [0, 1].map { Array.new(LAYERS) { Array.new(FAR + 1, 0) } }
scored_total = 0
seqs.each_with_index do |seq, l|
  bit = BIT.new(seq.size)
  last = {}
  seq.each_with_index do |(k, cyc), p|
    if (q = last[k])
      d = bit.prefix(p - 1) - bit.prefix(q) # distinct keys whose latest access lies in (q, p)
      bit.add(q, -1)
      bucket = d > MAX_C ? FAR : d
    else
      bucket = FAR
    end
    bit.add(p, 1)
    last[k] = p
    next if cyc < 0
    half = cyc < SPLIT ? 0 : 1
    hist[half][l][bucket] += 1
    scored_total += 1
  end
end

# misses_at(half, layer, C) = scored accesses with reuse distance >= C (LRU with C slots misses them)
def misses_at(hist, half, l, c)
  hist[half][l][c..FAR].sum
end

# ---- R1: miss curves ----
puts "# curves: half 0=train(first half of decode cycles) 1=eval(second half); full = both"
puts "curve\tlayer\tslots\ttrain_misses\teval_misses\tfull_misses"
curves = Array.new(LAYERS) { {} } # full-run curve, used for the R3 check
(0...LAYERS).each do |l|
  (MIN_C..MAX_C).each do |c|
    tr = misses_at(hist, 0, l, c); ev = misses_at(hist, 1, l, c)
    curves[l][c] = tr + ev
    puts format("curve\t%d\t%d\t%d\t%d\t%d", l, c, tr, ev, tr + ev)
  end
end

# ---- R3: uniform BASE baseline ----
uni_full = (0...LAYERS).sum { |l| curves[l][BASE] }
uni_tr = (0...LAYERS).sum { |l| misses_at(hist, 0, l, BASE) }
uni_ev = (0...LAYERS).sum { |l| misses_at(hist, 1, l, BASE) }
hit_full = 1.0 - uni_full.to_f / scored_total
puts "# uniform #{BASE}/layer, LRU, layer scope (stack-distance)"
puts "baseline\tuniform\tfull\thit_rate=#{format('%.4f', hit_full)}\tmisses=#{uni_full}\taccesses=#{scored_total}\tMB_per_cycle=#{format('%.1f', uni_full * BYTES / 1e6 / H)}"
puts "baseline\tuniform\ttrain\tmisses=#{uni_tr}"
puts "baseline\tuniform\teval\tmisses=#{uni_ev}"
$stderr.puts "scored_total=#{scored_total} uniform_full_misses=#{uni_full} hit=#{format('%.4f', hit_full)}"

# ---- T2: greedy marginal-gain allocation, total fixed at BASE*LAYERS, fitted on the train half ----
# T2 also replays every allocation directly (per-layer LRU with Hash, no stack distance) as a cross-check.
TOTAL = BASE * LAYERS
train_c = Array.new(LAYERS) { |l| Array.new(MAX_C + 2) { |c| c >= MIN_C && c <= MAX_C + 1 ? misses_at(hist, 0, l, c) : nil } }
SCORED_TR = hist[0].sum { |row| row.sum }
SCORED_EV = hist[1].sum { |row| row.sum }
CYC_TR = SPLIT
CYC_EV = H - SPLIT

# sign = +1 : greedy best (gives slot to the layer with the largest miss reduction)
# sign = -1 : inverted (gives slot to the layer with the smallest miss reduction)  [T3 sabotage]
def allocate(train_c, sign)
  alloc = Array.new(LAYERS, MIN_C)
  remaining = TOTAL - LAYERS * MIN_C
  abort "TOTAL below LAYERS*MIN_C" if remaining < 0
  remaining.times do
    best = nil; best_g = nil
    LAYERS.times do |l|
      c = alloc[l]
      next if c >= MAX_C
      g = train_c[l][c] - train_c[l][c + 1]
      if best.nil? || (sign > 0 ? g > best_g : g < best_g)
        best = l; best_g = g
      end
    end
    abort "no layer can take another slot" if best.nil?
    alloc[best] += 1
  end
  abort "allocation total #{alloc.sum} != #{TOTAL}" unless alloc.sum == TOTAL
  alloc
end

# Direct LRU replay with per-layer capacities; returns [train_misses, eval_misses]
def replay(seqs, caps, split)
  mtr = 0; mev = 0
  seqs.each_with_index do |seq, l|
    cap = caps[l]; h = {}
    seq.each do |k, c|
      if h.key?(k)
        h.delete(k); h[k] = true
        next
      end
      h.delete(h.first[0]) if h.size >= cap
      h[k] = true
      next if c < 0
      c < split ? mtr += 1 : mev += 1
    end
  end
  [mtr, mev]
end

def stack_misses(hist, caps, half)
  (0...LAYERS).sum { |l| misses_at(hist, half, l, caps[l]) }
end

def emit(name, split_name, misses, acc, cyc)
  format("result\t%s\t%s\thit=%.4f\tmisses=%d\taccesses=%d\tMB_per_cycle=%.1f",
         name, split_name, 1.0 - misses.to_f / acc, misses, acc, misses * BYTES / 1e6 / cyc)
end

uni = Array.new(LAYERS, BASE)
greedy = allocate(train_c, +1)
uni_tr_m = stack_misses(hist, uni, 0); uni_ev_m = stack_misses(hist, uni, 1)
gr_tr_m = stack_misses(hist, greedy, 0); gr_ev_m = stack_misses(hist, greedy, 1)

puts "# T2 results. train = first half of decode cycles (fit), eval = second half (held out)"
puts emit("uniform#{BASE}", "train", uni_tr_m, SCORED_TR, CYC_TR)
puts emit("uniform#{BASE}", "eval", uni_ev_m, SCORED_EV, CYC_EV)
puts emit("greedy", "train_insample", gr_tr_m, SCORED_TR, CYC_TR)
puts emit("greedy", "eval_heldout", gr_ev_m, SCORED_EV, CYC_EV)
puts "alloc\tgreedy\t" + greedy.each_with_index.map { |c, l| "L#{l}=#{c}" }.join(" ")
puts "alloc_stats\tgreedy\tmin=#{greedy.min}\tmax=#{greedy.max}\tsum=#{greedy.sum}\ttotal_required=#{TOTAL}"

# cross-check: direct replay must equal stack-distance counts
rep_uni = replay(seqs, uni, SPLIT)
rep_gr = replay(seqs, greedy, SPLIT)
puts "check\tuniform_replay\ttrain=#{rep_uni[0]}\teval=#{rep_uni[1]}\tstack=#{uni_tr_m}/#{uni_ev_m}\tmatch=#{rep_uni == [uni_tr_m, uni_ev_m]}"
puts "check\tgreedy_replay\ttrain=#{rep_gr[0]}\teval=#{rep_gr[1]}\tstack=#{gr_tr_m}/#{gr_ev_m}\tmatch=#{rep_gr == [gr_tr_m, gr_ev_m]}"
$stderr.puts "T2 greedy alloc min=#{greedy.min} max=#{greedy.max} eval_uniform=#{uni_ev_m} eval_greedy=#{gr_ev_m} replay_match=#{rep_uni == [uni_tr_m, uni_ev_m]} #{rep_gr == [gr_tr_m, gr_ev_m]}"

# ---- T3: sabotage. Inverted allocation (slots go to the WORST marginal layer) must score below uniform ----
inv = allocate(train_c, -1)
inv_tr_m = stack_misses(hist, inv, 0); inv_ev_m = stack_misses(hist, inv, 1)
puts emit("inverted", "train_insample", inv_tr_m, SCORED_TR, CYC_TR)
puts emit("inverted", "eval_heldout", inv_ev_m, SCORED_EV, CYC_EV)
puts "alloc\tinverted\t" + inv.each_with_index.map { |c, l| "L#{l}=#{c}" }.join(" ")
puts "alloc_stats\tinverted\tmin=#{inv.min}\tmax=#{inv.max}\tsum=#{inv.sum}"
inv_rep = replay(seqs, inv, SPLIT)
puts "check\tinverted_replay\ttrain=#{inv_rep[0]}\teval=#{inv_rep[1]}\tstack=#{inv_tr_m}/#{inv_ev_m}\tmatch=#{inv_rep == [inv_tr_m, inv_ev_m]}"
verdict = inv_ev_m > uni_ev_m ? "PASS (inverted held-out misses #{inv_ev_m} > uniform #{uni_ev_m})" : "FAIL (inverted held-out misses #{inv_ev_m} <= uniform #{uni_ev_m})"
puts "sabotage_check\tR4\t#{verdict}"
$stderr.puts "T3 inverted eval misses=#{inv_ev_m} uniform=#{uni_ev_m} greedy=#{gr_ev_m}"

# ---- T4: tg/s estimate (R5). cycle_ms = 50*(MB ratio) + 50; base cycle at uniform = 100 ms; base 17.7 tg/s ----
BASE_TGS = 17.7
def tgs_est(mb_ratio)
  BASE_TGS * 100.0 / (50.0 * mb_ratio + 50.0)
end
uni_ev_mb = uni_ev_m * BYTES / 1e6 / CYC_EV
gr_ev_mb = gr_ev_m * BYTES / 1e6 / CYC_EV
gr_tr_mb = gr_tr_m * BYTES / 1e6 / CYC_TR
uni_full_mb = uni_full * BYTES / 1e6 / H
[["heldout_vs_uniform_eval", gr_ev_mb / uni_ev_mb],
 ["heldout_vs_uniform_full", gr_ev_mb / uni_full_mb],
 ["insample_vs_uniform_train", gr_tr_mb / (uni_tr_m * BYTES / 1e6 / CYC_TR)]].each do |label, ratio|
  est = tgs_est(ratio)
  puts format("tgs\t%s\tmb_ratio=%.4f\tcycle_ms=%.2f\test_tgs=%.2f\tgain=%+.2f%%\tgate_5pct=%s",
              label, ratio, 50.0 * ratio + 50.0, est, (est / BASE_TGS - 1) * 100, est / BASE_TGS >= 1.05 ? "PASS" : "FAIL")
end
need = 100.0 / 1.05 # cycle ms needed for +5%
puts format("tgs_need\tcycle_ms<=%.2f\tmb_ratio<=%.4f (misses must fall %.1f%% vs uniform)", need, (need - 50.0) / 50.0, (1 - (need - 50.0) / 50.0) * 100)
