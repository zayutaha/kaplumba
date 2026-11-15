# V2: offline residency of drafted-row expert accesses in the 8-row decode trace (no model run).
# Input: ~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl (spec 17 source, 10 Nov).
# Per routes record: selected = rows*(top_k+1) ids, row-major, 512 = shared slot (dropped).
# Assumption (labelled in notes): row 0 of each decode record is the anchor (committed) token; rows 1..rows-1 are drafts.
require 'json'
CAP = Integer(ENV.fetch('CAP', '93'))          # per-layer LRU pool, as spec 17
MB_PER_EXPERT_LAYER = 2.08                     # MB, spec 17 notes
BLOCKS = 48
path = ARGV[0]
caches = Hash.new { |h, k| h[k] = {} }
s = Hash.new(0)
File.foreach(path) do |line|
  next unless line.include?('"type":"routes"')
  r = JSON.parse(line)
  rows = r['rows']; sel = r['selected']; stride = sel.size / rows
  per_row = (0...rows).map { |i| sel[i * stride, stride].reject { |e| e == 512 } }
  u = per_row.flatten.uniq
  cache = caches[r['block']]
  if r['phase'] == 'decode'
    anchor = per_row[0]
    draft_only = u - anchor
    misses = u.reject { |e| cache.key?(e) }
    s[:records] += 1
    s[:accesses] += u.size
    s[:misses] += misses.size
    s[:draft_only_misses] += (misses & draft_only).size
    s[:anchor_slots] += anchor.size
    s[:anchor_resident] += anchor.count { |e| cache.key?(e) }
    (1...rows).each do |i|
      s[:draft_slots] += per_row[i].size
      s[:draft_resident] += per_row[i].count { |e| cache.key?(e) }
    end
  end
  u.each { |e| cache.delete(e); cache[e] = true }
  cache.delete(cache.first[0]) while cache.size > CAP
end
cycles = s[:records].fdiv(BLOCKS)
hit = 1.0 - s[:misses].fdiv(s[:accesses])
puts "decode_cycles=#{cycles} (records #{s[:records]} / #{BLOCKS} blocks) CAP_per_layer=#{CAP}"
puts format("union-hit rate (LRU)                   %.4f (accesses %d, misses %d)", hit, s[:accesses], s[:misses])
puts format("demand MB per decode cycle (LRU)       %.1f", s[:misses] * MB_PER_EXPERT_LAYER / cycles)
puts format("anchor-row expert resident             %.4f (%d/%d)", s[:anchor_resident].fdiv(s[:anchor_slots]), s[:anchor_resident], s[:anchor_slots])
puts format("draft-row expert resident              %.4f (%d/%d)", s[:draft_resident].fdiv(s[:draft_slots]), s[:draft_resident], s[:draft_slots])
puts format("misses on draft-only experts / misses  %.4f", s[:draft_only_misses].fdiv(s[:misses]))
puts format("MB per cycle on draft-only misses      %.1f (upper bound on saving if drafts routed resident)", s[:draft_only_misses] * MB_PER_EXPERT_LAYER / cycles)
