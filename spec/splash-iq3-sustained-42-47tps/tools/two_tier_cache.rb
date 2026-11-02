#!/usr/bin/env ruby
# frozen_string_literal: true

# Historical policy replay, not a runtime cache implementation.
# L1 is modeled as per-block LRU; L2 as a global exclusive LRU victim tier with
# immediate service. It does not model payload copies, read timing, leases,
# physical per-layout slot distribution, or the selected global-arena design.
# Scored on request-1 decode from the paired trace.

require 'json'
require 'zlib'

path = ARGV[0] || 'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz'
request = (ARGV[1] || '1').to_i

class LRU
  attr_reader :h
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
    return nil if @cap.zero?
    @h.delete(key)
    @h[key] = true
    return nil if @h.size <= @cap
    victim = @h.first[0]
    @h.shift
    victim
  end

  def delete(key)
    @h.delete(key)
  end

  def size
    @h.size
  end
end

route_ctx = {}
accesses = []
Zlib::GzipReader.open(path) do |gz|
  gz.each_line do |line|
    r = JSON.parse(line)
    case r['kind']
    when 'route_begin'
      route_ctx[r['route']] = [r['block'], r['request'], r['phase']]
    when 'route_hit', 'route_miss'
      ctx = route_ctx[r['route']]
      next unless ctx
      block, req, phase = ctx
      accesses << [block, r['expert'], req, phase]
    end
  end
end

slot_bytes = 2_100_000.0
pairs = [
  [86, 0], [86, 1024], [86, 2048],
  [60, 3300], [60, 3400], [60, 3450], [60, 3500], [60, 3584],
  [100, 1024], [100, 1450], [100, 1536]
]

results = pairs.map do |c1, c2|
  l1 = Array.new(48) { LRU.new(c1) }
  l2 = LRU.new(c2)
  ssd = 0
  l2hits = 0
  scored = 0
  accesses.each do |block, expert, req, phase|
    key = [block, expert]
    pool = l1[block]
    if pool.include?(key)
      pool.touch(key)
      next
    end
    scored += 1 if req.to_s == request.to_s && phase == 'decode'
    if c2.positive? && l2.include?(key)
      l2hits += 1 if req.to_s == request.to_s && phase == 'decode'
      l2.delete(key)
    else
      ssd += 1 if req.to_s == request.to_s && phase == 'decode'
    end
    victim = pool.insert(key)
    l2.insert(victim) if victim
  end
  l1_bytes = c1 * 48 * slot_bytes
  l2_bytes = c2 * slot_bytes
  {
    c1_per_block: c1, c2_slots: c2,
    l1_bytes: l1_bytes.round, l2_bytes: l2_bytes.round,
    total_cache_bytes: (l1_bytes + l2_bytes).round,
    scored_l1_misses: scored,
    l2_hits_of_l1_misses: l2hits,
    ssd_demand_misses: ssd,
    ssd_reduction_vs_l1_only: nil,
    ssd_bytes_estimate: (ssd * slot_bytes).round,
    l2_hit_rate_of_l1_misses: scored.zero? ? nil : (l2hits.to_f / scored)
  }
end

baseline = results.find { |r| r[:c1_per_block] == 86 && r[:c2_slots].zero? }[:ssd_demand_misses]
results.each { |r| r[:ssd_reduction_vs_l1_only] = (baseline - r[:ssd_demand_misses]).to_f / baseline }
puts JSON.pretty_generate(
  scope: 'request-1 decode; per-block LRU L1; global LRU victim L2; exclusive; immediate L2 service',
  slot_bytes: slot_bytes,
  results: results
)
