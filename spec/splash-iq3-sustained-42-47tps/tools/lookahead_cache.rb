#!/usr/bin/env ruby
# frozen_string_literal: true

# Historical synthetic one-cycle lookahead retention replay.
#
# At cycle t the predictor names a set of experts it expects at t+1.  The L1
# pool protects those residents from eviction until t+1; the L2 is the global
# victim cache.  `coverage` is the fraction of the next set the predictor
# recalls; `precision` is the fraction of the protected set that is really in
# the next set. Candidate sets are sampled from future routes; this is not the
# real T4 predictor and is only a synthetic bound. The replay assumes immediate
# L2 service and does not model payload movement, read deadlines, or leases.
# Scored on request-1 decode.

require 'json'
require 'zlib'

path = ARGV[0] || 'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz'
request = (ARGV[1] || '1').to_i
c1 = (ARGV[2] || '60').to_i
c2 = (ARGV[3] || '3500').to_i
coverage = (ARGV[4] || '1.0').to_f
precision = (ARGV[5] || '1.0').to_f
seed = (ARGV[6] || '42').to_i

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

  def insert(key, protected = {})
    @h.delete(key)
    @h[key] = true
    return nil if @h.size <= @cap
    victim = @h.each_key.find { |k| !protected.include?(k) }
    victim ||= @h.first[0]
    @h.delete(victim)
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
sets = Hash.new { |h, k| h[k] = [] }
Zlib::GzipReader.open(path) do |gz|
  gz.each_line do |line|
    r = JSON.parse(line)
    case r['kind']
    when 'route_begin'
      route_ctx[r['route']] = [r['block'], r['cycle'], r['request'], r['phase']]
      sets[[r['request'], r['block'], r['cycle']]] = []
    when 'route_hit', 'route_miss'
      ctx = route_ctx[r['route']]
      next unless ctx
      block, cycle, req, phase = ctx
      accesses << [block, r['expert'], cycle, req, phase]
      sets[[req, block, cycle]] << r['expert']
    end
  end
end

# Protected set = predicted next cycle's experts.  `true_hits` of them are
# really next; `false_hits` are not, and still occupy protected L1 slots.
rng = Random.new(seed)
protected_sets = {}
sets.each do |(req, block, cycle), experts|
  nxt = sets.fetch([req, block, cycle + 1], [])
  next if nxt.empty?
  uniq = nxt.uniq
  count = (uniq.length * coverage).round
  picked = uniq.sample(count, random: rng)
  false_count = precision >= 1.0 ? 0 : (picked.length * (1.0 - precision) / precision).round
  all = experts + uniq
  false_pool = (0...512).to_a - all
  picked += false_pool.sample(false_count, random: rng)
  protected_sets[[req, block, cycle]] = picked
end

l1 = Array.new(48) { LRU.new(c1) }
l2 = LRU.new(c2)
ssd = 0
l2hits = 0
l1hits = 0
scored = 0
l1_protect = ENV['L1_PROTECT'] == '1'
l2_protect = ENV['L2_PROTECT'] == '1'
l2_protected_sets = Hash.new { |h, k| h[k] = {} }
if l2_protect
  protected_sets.each do |(req, block, cycle), experts|
    experts.each { |e| l2_protected_sets[[req, cycle]][[block, e]] = true }
  end
end
accesses.each do |block, expert, cycle, req, phase|
  key = [block, expert]
  pool = l1[block]
  l2_protected = l2_protect ? l2_protected_sets[[req, cycle]] : {}
  if pool.include?(key)
    pool.touch(key)
    l1hits += 1 if req.to_s == request.to_s && phase == 'decode'
    next
  end
  scored += 1 if req.to_s == request.to_s && phase == 'decode'
  if c2.positive? && l2.include?(key)
    l2hits += 1 if req.to_s == request.to_s && phase == 'decode'
    l2.delete(key)
  else
    ssd += 1 if req.to_s == request.to_s && phase == 'decode'
  end
  l1_protected = l1_protect ? protected_sets[[req, block, cycle]] : nil
  l1_protected_set = l1_protected ? l1_protected.to_h { |e| [[block, e], true] } : {}
  victim = pool.insert(key, l1_protected_set)
  l2.insert(victim, l2_protected) if victim
end

slot_bytes = 2_100_000.0
demand_bytes = ssd * slot_bytes
puts JSON.generate(
  c1: c1, c2: c2, coverage: coverage, precision: precision, seed: seed,
  l1_bytes: c1 * 48 * slot_bytes, l2_bytes: c2 * slot_bytes,
  total_cache_bytes: (c1 * 48 + c2) * slot_bytes,
  scored_l1_misses: scored, l1_hits: l1hits, l2_hits: l2hits,
  ssd_demand_misses: ssd, ssd_bytes: demand_bytes,
  t_at_5GBps: demand_bytes / 5e9,
  tok_at_5GBps_compute_2p56: 128.0 / [demand_bytes / 5e9, 2.56].max,
  note: 'one-cycle lookahead, L1 protection, global LRU L2, request-1 decode'
)
