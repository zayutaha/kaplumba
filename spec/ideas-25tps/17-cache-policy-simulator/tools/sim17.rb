# Offline cache-policy simulator for spec/ideas-25tps/17-cache-policy-simulator.
# usage: nice -n 19 ruby sim17.rb <routes.jsonl> [slots_per_layer=93]
# Input: "routes" records (block = MoE layer 0..47, phase, rows, top_k, selected[]).
# Each record = one batched demand for a layer: unique experts < 512 (512 = shared slot, dropped).
# Scopes: :layer = one pool per layer (slots_per_layer each, as the arena-per-pool engine does);
#         :global = one pool of slots_per_layer*48 shared by all layers.
# Only decode accesses are scored; prefill accesses warm the cache unscored.
require "json"

class MinHeap
  def initialize; @a = []; end
  def push(x)
    @a << x; i = @a.size - 1
    while i > 0
      p = (i - 1) / 2
      break if (@a[p] <=> @a[i]) <= 0
      @a[p], @a[i] = @a[i], @a[p]; i = p
    end
  end
  def pop
    return nil if @a.empty?
    top = @a[0]; last = @a.pop
    unless @a.empty?
      @a[0] = last; i = 0; n = @a.size
      loop do
        l = 2 * i + 1; r = l + 1; m = i
        m = l if l < n && (@a[l] <=> @a[m]) < 0
        m = r if r < n && (@a[r] <=> @a[m]) < 0
        break if m == i
        @a[m], @a[i] = @a[i], @a[m]; i = m
      end
    end
    top
  end
end

PATH = ARGV[0] or abort "usage: sim17.rb routes.jsonl [slots_per_layer]"
SLOTS = (ARGV[1] || 93).to_i
LAYERS = 48
BYTES = 51153731584.0 / (LAYERS * 512) # experts.bin bytes / (layers*experts): average bytes per (layer,expert)

# ---- parse ----
keys = []; layer = []; scored = []
freq_prefill = Hash.new { |h, k| h[k] = Hash.new(0) }
rows_hist = Hash.new(0); cycles = 0; records = 0; reqs = Hash.new(0)
File.foreach(PATH) do |line|
  next unless line.start_with?('{"type":"routes"')
  r = JSON.parse(line)
  records += 1
  b = r["block"]; dec = r["phase"] == "decode"
  rows_hist[r["rows"]] += 1 if dec && b == 0
  cycles += 1 if dec && b == 0
  reqs[(r["row_contexts"] || [[nil]])[0][0]] += 1
  ex = []
  (r["selected"] || []).each { |e| ex << e if e.is_a?(Integer) && e >= 0 && e < 512 }
  ex.uniq!
  ex.each do |e|
    freq_prefill[b][e] += 1 unless dec
    keys << b * 512 + e; layer << b; scored << dec
  end
end
N = keys.size
nxt = Array.new(N); last = {}
(N - 1).downto(0) { |i| nxt[i] = last[keys[i]] || N; last[keys[i]] = i }
$stderr.puts "records=#{records} accesses=#{N} decode_cycles(block0)=#{cycles} requests=#{reqs.size}"
$stderr.puts "rows histogram (decode, block0): #{rows_hist.sort.to_h}"

def hotpins(freq_prefill, scope, n)
  if scope == :layer
    freq_prefill.flat_map { |b, h| h.sort_by { |e, c| [-c, e] }.first(n).map { |e, _| b * 512 + e } }
  else
    all = freq_prefill.flat_map { |b, h| h.map { |e, c| [c, b * 512 + e] } }
    all.sort_by { |c, k| [-c, k] }.first(n * LAYERS).map(&:last)
  end
end

def simulate(policy, scope, cap_per_layer, keys, layer, scored, nxt, pins)
  cap = scope == :layer ? cap_per_layer : cap_per_layer * LAYERS
  pool_of = ->(i) { scope == :layer ? layer[i] : 0 }
  pool = Hash.new { |h, p| h[p] = { keys: {}, pr: {}, heap: MinHeap.new } }
  pin_set = pins.to_h { |k| [k, true] }
  pins.each do |k|
    p = scope == :layer ? k / 512 : 0
    pool[p][:keys][k] = true
  end
  freq = Hash.new(0)
  hits = 0; total = 0; misses = 0
  keys.each_index do |i|
    k = keys[i]; p = pool_of.(i); st = pool[p]; cur = layer[i]
    freq[k] += 1
    prio =
      case policy
      when :lru, :hotpin then [i, 0]
      when :lfu then [freq[k], i]
      when :belady then [-nxt[i], 0]
      when :layer then [i, 0]
      end
    hit = st[:keys].key?(k)
    if hit
      unless pin_set[k]
        st[:pr][k] = prio; st[:heap].push([prio[0], prio[1], k])
      end
    else
      if st[:keys].size >= cap
        if policy == :layer
          victim = st[:keys].keys.reject { |kk| pin_set[kk] }.min_by do |kk|
            dist = ((kk / 512) - cur) % LAYERS
            [-dist, st[:pr][kk][0]]
          end
          st[:keys].delete(victim); st[:pr].delete(victim)
        else
          loop do
            e = st[:heap].pop
            abort "heap exhausted" if e.nil?
            kk = e[2]
            next unless st[:keys].key?(kk) && st[:pr][kk] == [e[0], e[1]]
            st[:keys].delete(kk); st[:pr].delete(kk); break
          end
        end
      end
      st[:keys][k] = true
      unless pin_set[k]
        st[:pr][k] = prio; st[:heap].push([prio[0], prio[1], k])
      end
    end
    next unless scored[i]
    total += 1
    if hit then hits += 1 else misses += 1 end
  end
  { hit: hits.to_f / total, misses: misses, total: total }
end

results = []
(ENV["SCOPES"] || "layer,global").split(",").map(&:to_sym).each do |scope|
  { lru: [:lru, []], lfu: [:lfu, []], layer_aware: [:layer, []],
    hotpin23: [:hotpin, hotpins(freq_prefill, scope, 23)],
    hotpin46: [:hotpin, hotpins(freq_prefill, scope, 46)],
    belady: [:belady, []] }.each do |name, (pol, pins)|
    next if ENV["ONLY"] && !ENV["ONLY"].split(",").include?(name.to_s)
    t0 = Time.now
    r = simulate(pol, scope, SLOTS, keys, layer, scored, nxt, pins)
    mb_cycle = r[:misses] * BYTES / 1e6 / cycles
    results << [scope, name, r[:hit], mb_cycle, r[:misses], r[:total]]
    $stderr.puts "#{scope} #{name} done #{(Time.now - t0).round(1)}s"
  end
end
puts "scope\tpolicy\thit_rate\tMB_per_decode_cycle\tscored_misses\tscored_accesses"
results.each { |s, n, h, m, mi, t| puts format("%s\t%s\t%.4f\t%.1f\t%d\t%d", s, n, h, m, mi, t) }
