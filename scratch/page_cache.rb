#!/usr/bin/env ruby
# frozen_string_literal: true

# Page-cache screen over the actual request-1 decode demand-miss sequence.
# Every demand miss is a read that the OS page cache could have retained.
# An LRU of N slots models the clean file pages macOS can keep outside the
# model process.  A hit here is a memory read instead of an SSD read.

require 'json'
require 'zlib'

path = ARGV[0] || 'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz'
request = (ARGV[1] || '1').to_i
caps = (ARGV[2] || '256,512,1024,1536,2048,2560,3072').split(',').map(&:to_i)

route_ctx = {}
misses = []
Zlib::GzipReader.open(path) do |gz|
  gz.each_line do |line|
    r = JSON.parse(line)
    case r['kind']
    when 'route_begin'
      route_ctx[r['route']] = [r['block'], r['request'], r['phase']]
    when 'route_miss'
      ctx = route_ctx[r['route']]
      next unless ctx
      block, req, phase = ctx
      misses << [block, r['expert']] if req.to_s == request.to_s && phase == 'decode'
    end
  end
end

results = caps.map do |cap|
  h = {}
  hits = 0
  misses.each do |key|
    if h.key?(key)
      hits += 1
      h.delete(key)
    end
    h[key] = true
    h.shift while h.size > cap
  end
  { cap_slots: cap, bytes_estimate: cap * 2_100_000,
    demand_misses: misses.length, page_hits: hits,
    ssd_misses: misses.length - hits,
    hit_rate: hits.to_f / misses.length }
end

puts JSON.pretty_generate(
  scope: 'request-1 decode route_miss sequence only; LRU page cache; immediate memory hit; no prefetch pollution',
  demand_misses: misses.length,
  results: results
)
