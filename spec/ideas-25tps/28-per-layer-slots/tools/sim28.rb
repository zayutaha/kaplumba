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
