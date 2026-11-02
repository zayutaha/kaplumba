#!/usr/bin/env ruby
# frozen_string_literal: true

# Spatial-locality screen for larger expert reads.
#
# For each request-1 decode (block, cycle), collect the routed expert IDs.
# The GGUF stores each projection tensor as all experts in ID order, so a
# larger read can cover a contiguous window of adjacent expert IDs.  This
# script measures how often routed experts cluster, the window amplification,
# and whether the measured 4 MiB read rate (5.3 GB/s) would beat the measured
# 720 KiB read rate (3.3 GB/s) after paying for the extra bytes.

require 'json'
require 'zlib'

path = ARGV[0] || 'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz'
request = (ARGV[1] || '1').to_i
row_bytes = (ARGV[2] || '720').to_f * 1024
rate_small = (ARGV[3] || '3.30').to_f * 1e9
rate_large = (ARGV[4] || '5.30').to_f * 1e9

route_ctx = {}
sets = Hash.new { |h, k| h[k] = [] }
Zlib::GzipReader.open(path) do |gz|
  gz.each_line do |line|
    r = JSON.parse(line)
    case r['kind']
    when 'route_begin'
      route_ctx[r['route']] = [r['block'], r['cycle'], r['request'], r['phase']]
    when 'route_hit', 'route_miss'
      ctx = route_ctx[r['route']]
      next unless ctx
      block, cycle, req, phase = ctx
      next unless req.to_s == request.to_s && phase == 'decode'
      sets[[block, cycle]] << r['expert']
    end
  end
end

# Greedy cover of a sorted set with fixed-width windows [start, start+w-1].
def windows_for(experts, width)
  sorted = experts.uniq.sort
  count = 0
  i = 0
  while i < sorted.length
    start = sorted[i]
    limit = start + width - 1
    i += 1 while i < sorted.length && sorted[i] <= limit
    count += 1
  end
  count
end

rows = []
sets.each do |(block, cycle), experts|
  uniq = experts.uniq.sort
  next if uniq.empty?
  span = uniq.last - uniq.first + 1
  density = uniq.length.to_f / span
  # fraction with another routed expert within distance d
  frac = {}
  [1, 2, 3, 4, 5, 6].each do |d|
    hit = uniq.count do |e|
      # binary search neighbors is overkill here; sets are small
      uniq.any? { |o| o != e && (o - e).abs <= d }
    end
    frac[d] = hit.to_f / uniq.length
  end
  w5 = windows_for(uniq, 5)
  w6 = windows_for(uniq, 6)
  w8 = windows_for(uniq, 8)
  rows << {
    block: block, cycle: cycle, experts: uniq.length, span: span, density: density,
    neighbor_fraction: frac, windows5: w5, windows6: w6, windows8: w8
  }
end
raise 'no decode sets' if rows.empty?

total_experts = rows.sum { |r| r[:experts] }
total_w5 = rows.sum { |r| r[:windows5] }
total_w6 = rows.sum { |r| r[:windows6] }
total_w8 = rows.sum { |r| r[:windows8] }

# Each expert has three projection rows.  A window of W reads W rows per
# projection; useful bytes are one row per routed expert per projection.
def scheme(rows, key, width, row_bytes, rate_small, rate_large)
  useful = rows.sum { |r| r[:experts] } * 3 * row_bytes
  read = rows.sum { |r| r[key] } * width * 3 * row_bytes
  t_small = useful / rate_small
  t_large = read / rate_large
  { width: width, useful_bytes: useful, read_bytes: read,
    amplification: read.to_f / useful, small_s: t_small, large_s: t_large,
    speedup: t_small / t_large }
end

result = {
  scope: 'request-1 decode route sets, adjacent expert IDs only, three projection rows per expert',
  cycles: rows.length, routed_expert_instances: total_experts,
  dense_window_5: scheme(rows, :windows5, 5, row_bytes, rate_small, rate_large),
  dense_window_6: scheme(rows, :windows6, 6, row_bytes, rate_small, rate_large),
  dense_window_8: scheme(rows, :windows8, 8, row_bytes, rate_small, rate_large),
  mean_neighbor_fraction: (1..6).to_h { |d| [d, rows.sum { |r| r[:neighbor_fraction][d] } / rows.length.to_f] },
  mean_density: rows.sum { |r| r[:density] } / rows.length.to_f,
  median_experts_per_cycle_block: rows.map { |r| r[:experts] }.sort[rows.length / 2],
  rows: rows
}
puts JSON.pretty_generate(result)
