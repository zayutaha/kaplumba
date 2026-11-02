#!/usr/bin/env ruby
# frozen_string_literal: true

# Historical exact-ARC-eviction victim-cache replay.
#
# The paired ExpertSlotTrace records each slot_claim together with the
# (evicted_block, evicted_expert) pair.  We insert every real ARC eviction into
# a global LRU "page cache" and check it on each request-1 decode route_miss.
# This idealized replay counts an L2 hit immediately, without payload-copy,
# memory-placement, read-timing, lease, or scheduling costs. It is a retention
# bound, not evidence for the global slot arena's live performance.

require 'json'
require 'zlib'

path = ARGV[0] || 'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz'
request = (ARGV[1] || '1').to_i
cap_slots = (ARGV[2] || '0').to_i
reset_at_decode = (ARGV[3] == 'reset')

class LRU
  def initialize(cap)
    @cap = cap
    @h = {}
  end

  def include?(key)
    @h.key?(key)
  end

  def touch(key)
    @h.delete(key)
    @h[key] = true
  end

  def insert(key)
    return if @cap.zero?
    @h.delete(key)
    @h[key] = true
    @h.shift while @h.size > @cap
  end

  def delete(key)
    @h.delete(key)
  end

  def size
    @h.size
  end
end

l2 = LRU.new(cap_slots)
misses = 0
l2_hits = 0
ssd_misses = 0
evictions = 0
decode_started = false
route_phase = {}
scored = false

Zlib::GzipReader.open(path) do |gz|
  gz.each_line do |line|
    r = JSON.parse(line)
    case r['kind']
    when 'route_begin'
      route_phase[r['route']] = [r['request'], r['phase'], r['cycle']]
      if reset_at_decode && !decode_started && r['request'].to_s == request.to_s && r['phase'] == 'decode'
        l2 = LRU.new(cap_slots)
        decode_started = true
      end
    when 'route_miss'
      req, phase, _cycle = route_phase[r['route']]
      next unless req.to_s == request.to_s && phase == 'decode'
      scored = true
      misses += 1
      key = [r['block'], r['expert']]
      if l2.include?(key)
        l2_hits += 1
        l2.delete(key) # promote back into L1
      else
        ssd_misses += 1
      end
    when 'slot_claim'
      eb = r['evicted_block']
      ee = r['evicted_expert']
      next if eb.nil? || ee.nil?
      next if eb == 4_294_967_295 || ee == 4_294_967_295
      evictions += 1
      l2.insert([eb, ee])
    end
  end
end

raise 'no scored decode misses' unless scored
puts JSON.generate(
  request: request, cap_slots: cap_slots, reset_at_decode: reset_at_decode,
  arc_decode_misses: misses, l2_hits: l2_hits, ssd_misses: ssd_misses,
  l2_hit_rate_of_misses: misses.zero? ? nil : (l2_hits.to_f / misses),
  reduction_of_ssd_misses: misses.zero? ? nil : (l2_hits.to_f / misses),
  evictions_seen: evictions,
  l2_bytes_estimate: cap_slots * 2_100_000,
  note: 'exact ARC evictions, global LRU victim cache, immediate L2 hit, request-1 decode only'
)
