# Cross-layer slot pooling simulator for spec 40 section S5.
# Evaluates global pooling with per-layer floor F (sweep F = 0, 20, 45, 70, 93)
# vs per-layer fixed 93 and vs shipped per-layer optimal table (spec engine-per-layer-slots plan.md).
# Hard rules: OFFLINE ONLY, nice -n 19.

require "json"
require "set"

PATH = ARGV[0] || "trace-b0.jsonl"
RUNS = (ARGV[1] || "fixed93_lru,fixed93_lrup,opt_table_lru,opt_table_lrup,global_lrup:0,global_lrup:20,global_lrup:45,global_lrup:70,global_lrup:93,global_lrfu:0,global_lrfu:20,global_lrfu:45,global_lrfu:70").split(",")
INVERT = ENV["INVERT"] == "1"

LAYERS = 48
EXP = 512
NK = LAYERS * EXP
TOTAL_SLOTS = 4464
BYTES = 51153731584.0 / NK

OPT_SLOTS = [
  115, 122, 112,  76,  95, 106, 115, 106,  84,  78,  82,  89,
  117,  95,  94,  68,  74,  94, 123,  94, 103,  96, 129,  77,
   90,  75,  81,  85,  99,  93,  85,  58,  69,  90, 108,  92,
   93, 106, 152,  62,  63,  84, 112,  72,  88,  92,  82,  89
]
abort "OPT_SLOTS sum mismatch" unless OPT_SLOTS.sum == TOTAL_SLOTS

keys = []; layer = []; scored = []; cyc_of = []; rec = []; rec_keys = []
cyc = 0; cycles = 0; rc = -1

File.foreach(PATH) do |line|
  next unless line.start_with?('{"type":"routes"')
  r = JSON.parse(line)
  b = r["block"]; dec = r["phase"] == "decode"
  if dec && b == 0
    cyc += 1; cycles += 1
  end
  rc += 1
  ex = []
  (r["selected"] || []).each { |e| ex << e if e.is_a?(Integer) && e >= 0 && e < 512 }
  ex.uniq!
  rec_keys << ex.map { |e| b * 512 + e }
  ex.each do |e|
    keys << b * 512 + e; layer << b; scored << dec; cyc_of << cyc; rec << rc
  end
end

HALF = cycles / 2
N = keys.size

nxt = Array.new(N)
last_i = {}
(N - 1).downto(0) { |i| nxt[i] = last_i[keys[i]] || N; last_i[keys[i]] = i }

simulate = lambda do |run_spec|
  parts = run_spec.split(":")
  pol = parts[0]
  param = parts[1] ? parts[1].to_i : nil
  param2 = parts[2] ? parts[2].to_f : 0.03 # alpha for LRFU/EWMA

  hits = [0, 0]; tot = [0, 0]
  cur = -1; cs = Set.new

  case pol
  when "fixed93_lru", "fixed93_lrup", "fixed93_belady", "opt_table_lru", "opt_table_lrup", "opt_table_belady"
    # Per-layer partitioned allocation
    caps = pol.start_with?("fixed93") ? Array.new(LAYERS, 93) : OPT_SLOTS
    is_lrup = pol.end_with?("lrup")
    is_belady = pol.end_with?("belady")

    res = Array.new(LAYERS) { {} }

    (0...N).each do |i|
      k = keys[i]; b = layer[i]; pl = res[b]
      if rec[i] != cur
        cur = rec[i]; cs = Set.new(rec_keys[cur])
      end

      hit = pl.key?(k)
      if hit
        if is_belady
          pl[k] = nxt[i]
        else
          pl.delete(k); pl[k] = true
        end
      else
        if pl.size >= caps[b]
          victim = if is_belady
            best = nil; best_v = nil
            pl.each do |x, v|
              if best.nil? || (INVERT ? v < best_v : v > best_v)
                best = x; best_v = v
              end
            end
            best
          elsif is_lrup
            if INVERT
              pl.keys.reverse_each.find { |x| !cs.include?(x) } || pl.keys.last
            else
              pl.keys.find { |x| !cs.include?(x) } || pl.keys.first
            end
          else # lru
            INVERT ? pl.keys.last : pl.keys.first
          end
          pl.delete(victim)
        end
        pl[k] = (is_belady ? nxt[i] : true)
      end

      next unless scored[i]
      h = cyc_of[i] > HALF ? 1 : 0
      tot[h] += 1
      hits[h] += 1 if hit
    end

  when "global_lru", "global_lrup", "global_belady", "global_lrfu", "global_lrfu_opt"
    # Cross-layer global slot pooling with per-layer floor F
    floor_f = param || 0
    fl_ = (pol == "global_lrfu_opt") ? OPT_SLOTS.map { |x| [x - floor_f, 0].max } : Array.new(LAYERS, floor_f)
    is_prot = (pol == "global_lrup" || pol == "global_lrfu" || pol == "global_lrfu_opt" || pol == "global_belady")
    is_lrfu = (pol == "global_lrfu" || pol == "global_lrfu_opt")
    is_belady = (pol == "global_belady")
    alpha = param2

    res = Array.new(LAYERS) { {} }
    total_resident = 0
    t_global = 0

    ew = Array.new(LAYERS) { Array.new(EXP, 0.0) } if is_lrfu

    (0...N).each do |i|
      k = keys[i]; b = layer[i]; pl = res[b]
      t_global += 1

      if rec[i] != cur
        cur = rec[i]; cs = Set.new(rec_keys[cur])
        if is_lrfu && alpha > 0.0
          decay = 1.0 - alpha
          512.times { |e| ew[b][e] *= decay }
          rec_keys[cur].each { |rk| ew[b][rk % EXP] += alpha }
        end
      end

      hit = pl.key?(k)
      if hit
        if is_belady
          pl[k] = nxt[i]
        else
          # Update LRU order
          pl.delete(k); pl[k] = t_global
        end
      else
        if total_resident < TOTAL_SLOTS
          pl[k] = (is_belady ? nxt[i] : t_global)
          total_resident += 1
        else
          # Global cache is full (4464 slots). Eviction required.
          # 1. Identify L2 candidate slots across all layers with size > floor_f
          # In GlobalSlotPool.hpp, block b's oldest (size - floor_f) slots are Tier L2.
          # Since res[b'] is maintained in LRU order, the first (size - floor_f) keys are L2!
          victim = nil

          if is_lrfu
            # For LRFU, scan all L2 candidate keys across blocks exceeding floor_f
            best_sc = INVERT ? -Float::INFINITY : Float::INFINITY
            best_t = INVERT ? -Float::INFINITY : Float::INFINITY
            best_v = nil

            LAYERS.times do |b_idx|
              pl_idx = res[b_idx]
              num_l2 = pl_idx.size - fl_[b_idx]
              next if num_l2 <= 0
              count = 0
              pl_idx.each do |cand_k, cand_t|
                break if count >= num_l2
                count += 1
                next if is_prot && cs.include?(cand_k)
                sc = ew[b_idx][cand_k % EXP]
                if INVERT
                  if sc > best_sc || (sc == best_sc && cand_t > best_t)
                    best_sc = sc; best_t = cand_t; best_v = cand_k
                  end
                else
                  if sc < best_sc || (sc == best_sc && cand_t < best_t)
                    best_sc = sc; best_t = cand_t; best_v = cand_k
                  end
                end
              end
            end

            victim = best_v
            # Fallback to own L1 if no L2 candidate
            if victim.nil?
              cand = is_prot ? pl.keys.reject { |x| cs.include?(x) } : pl.keys
              cand = pl.keys if cand.empty?
              victim = if INVERT
                cand.max_by { |x| [ew[b][x % EXP], pl[x]] }
              else
                cand.min_by { |x| [ew[b][x % EXP], pl[x]] }
              end
            end

          elsif is_belady
            # Global Belady: find candidate in L2 with max nxt[i]
            best_v = nil; best_nxt = INVERT ? Float::INFINITY : -Float::INFINITY
            LAYERS.times do |b_idx|
              pl_idx = res[b_idx]
              num_l2 = pl_idx.size - fl_[b_idx]
              next if num_l2 <= 0
              count = 0
              pl_idx.each do |cand_k, cand_nxt|
                break if count >= num_l2
                count += 1
                next if is_prot && cs.include?(cand_k)
                if INVERT
                  if cand_nxt < best_nxt
                    best_nxt = cand_nxt; best_v = cand_k
                  end
                else
                  if cand_nxt > best_nxt
                    best_nxt = cand_nxt; best_v = cand_k
                  end
                end
              end
            end
            victim = best_v
            if victim.nil?
              cand = is_prot ? pl.keys.reject { |x| cs.include?(x) } : pl.keys
              cand = pl.keys if cand.empty?
              victim = if INVERT
                cand.min_by { |x| pl[x] }
              else
                cand.max_by { |x| pl[x] }
              end
            end

          else
            # Global LRU / LRUP
            # Because keys in each pl_idx are in ascending LRU order, the oldest L2 candidate
            # for block b_idx is the first L2 key not in cs.
            # We only need to check at most 48 candidates!
            best_v = nil
            best_t = INVERT ? -Float::INFINITY : Float::INFINITY

            if INVERT
              # Inverted sabotage: pick newest L2 slot across all blocks
              LAYERS.times do |b_idx|
                pl_idx = res[b_idx]
                num_l2 = pl_idx.size - fl_[b_idx]
                next if num_l2 <= 0
                keys_l2 = pl_idx.keys[0...num_l2]
                keys_l2.reverse_each do |cand_k|
                  next if is_prot && cs.include?(cand_k)
                  cand_t = pl_idx[cand_k]
                  if cand_t > best_t
                    best_t = cand_t; best_v = cand_k
                  end
                  break # Found the newest valid L2 key for this block
                end
              end
            else
              # Normal LRU: each block's oldest L2 candidate is the first valid key
              LAYERS.times do |b_idx|
                pl_idx = res[b_idx]
                num_l2 = pl_idx.size - fl_[b_idx]
                next if num_l2 <= 0
                count = 0
                pl_idx.each do |cand_k, cand_t|
                  break if count >= num_l2
                  count += 1
                  next if is_prot && cs.include?(cand_k)
                  if cand_t < best_t
                    best_t = cand_t; best_v = cand_k
                  end
                  break # Found the oldest for this block, no other key in this block can be older
                end
              end
            end

            victim = best_v
            # Fallback to own L1 if no L2 candidate
            if victim.nil?
              cand = is_prot ? pl.keys.reject { |x| cs.include?(x) } : pl.keys
              cand = pl.keys if cand.empty?
              victim = INVERT ? cand.last : cand.first
            end
          end

          # Remove victim from its owning layer
          v_block = victim / EXP
          res[v_block].delete(victim)
          # Install new key into layer b
          pl[k] = (is_belady ? nxt[i] : t_global)
        end
      end

      next unless scored[i]
      h = cyc_of[i] > HALF ? 1 : 0
      tot[h] += 1
      hits[h] += 1 if hit
    end
  else
    abort "Unknown policy: #{pol}"
  end

  { tune_hit: hits[0].to_f / tot[0], held_hit: hits[1].to_f / tot[1],
    held_miss: tot[1] - hits[1], held_total: tot[1], full_hit: (hits[0] + hits[1]).to_f / (tot[0] + tot[1]) }
end

$stderr.puts "records=#{rc + 1} accesses=#{N} decode_cycles=#{cycles} tune_cycles=#{HALF} heldout_cycles=#{cycles - HALF} INVERT=#{INVERT}"
puts "policy\tparam\ttune_hit\theldout_hit\theldout_misses\theldout_MB_per_cycle\tfull_hit"

RUNS.each do |spec|
  t0 = Time.now
  r = simulate.call(spec)
  mb = r[:held_miss] * BYTES / 1e6 / (cycles - HALF)
  puts format("%s%s\t%s\t%.4f\t%.4f\t%d\t%.1f\t%.4f", INVERT ? "INV-" : "", spec, spec.split(":")[1] || "-", r[:tune_hit], r[:held_hit], r[:held_miss], mb, r[:full_hit])
  $stderr.puts "#{spec} done #{(Time.now - t0).round(1)}s"
end
