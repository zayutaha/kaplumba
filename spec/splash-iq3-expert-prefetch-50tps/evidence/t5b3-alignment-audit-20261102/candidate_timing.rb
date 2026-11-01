#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'zlib'

TRACE = 'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz'
REQUEST = '1'
KEEP = %w[route_begin route_hit route_miss read_ahead_plan read_ahead_start slot_published].freeze

events = []
Zlib::GzipReader.open(TRACE) do |gzip|
  gzip.each_line do |line|
    event = JSON.parse(line)
    events << event if event['type'] == 'event' && KEEP.include?(event['kind'])
  end
end

decode_routes = events.select do |event|
  event['kind'] == 'route_begin' && event['request'].to_s == REQUEST && event['phase'] == 'decode'
end.to_h { |event| [event['route'], true] }

candidate_key = ->(event) { [event['source_route'], event['block'], event['expert']] }
plans = {}
events.select { |event| event['kind'] == 'read_ahead_plan' && decode_routes[event['source_route']] && event['candidate_admission'] }.each do |event|
  Array(event['experts']).each do |expert|
    key = [event['source_route'], event['block'], expert]
    raise "duplicate admitted candidate plan #{key.inspect}" if plans.key?(key)
    plans[key] = event
  end
end

starts = events.select { |event| event['kind'] == 'read_ahead_start' && decode_routes[event['source_route']] }
start_by_candidate = {}
starts.each do |event|
  key = candidate_key.call(event)
  raise "read-ahead start without unique admitted plan #{key.inspect}" unless plans.key?(key)
  raise "duplicate read-ahead start #{key.inspect}" if start_by_candidate.key?(key)
  start_by_candidate[key] = event
end
raise "admitted plan/start mismatch: #{plans.length} plans, #{starts.length} starts" unless plans.keys.sort == start_by_candidate.keys.sort

publications = Hash.new { |hash, key| hash[key] = [] }
accesses = Hash.new { |hash, key| hash[key] = [] }
events.each do |event|
  expert_key = [event['block'], event['pool'], event['expert']]
  publications[expert_key] << event if event['kind'] == 'slot_published'
  if %w[route_hit route_miss].include?(event['kind']) && event['request'].to_s == REQUEST && decode_routes[event['route']]
    accesses[expert_key] << event
  end
end

rows = starts.map do |start|
  key = [start['block'], start['pool'], start['expert']]
  published = publications[key].find { |event| event['sequence'] > start['sequence'] }
  same_key_accesses = accesses[key]
  first_access = same_key_accesses.find { |event| event['sequence'] > start['sequence'] }
  next_access = published && same_key_accesses.find { |event| event['sequence'] > published['sequence'] }
  [start, published, first_access, next_access]
end

stats = lambda do |values|
  sorted = values.compact.sort
  raise 'empty timing distribution' if sorted.empty?
  [sorted.first, sorted[sorted.length / 2], sorted[(sorted.length * 0.95).floor], sorted.last]
end

published_rows = rows.select { |_start, published, _access, _next| published }
late = rows.select { |_start, published, access, _next| published && access && access['sequence'] < published['sequence'] }
late_misses = late.count { |_start, _published, access, _next| access['kind'] == 'route_miss' }
late_hits = late.count { |_start, _published, access, _next| access['kind'] == 'route_hit' }
next_hits = rows.count { |_start, _published, _access, next_access| next_access && next_access['kind'] == 'route_hit' }
next_misses = rows.count { |_start, _published, _access, next_access| next_access && next_access['kind'] == 'route_miss' }
no_publication = rows.count { |_start, published, _access, _next| published.nil? }
no_later_use = published_rows.count { |_start, _published, _access, next_access| next_access.nil? }

puts "decode_routes=#{decode_routes.length} admitted_plans=#{plans.length} starts=#{starts.length} published=#{published_rows.length} no_publication=#{no_publication}"
puts "first_access_before_publish=#{late.length} (route_miss=#{late_misses}, route_hit=#{late_hits})"
puts "first_access_after_publish_hit=#{next_hits} miss=#{next_misses} no_later_use=#{no_later_use}"
puts "start_to_first_access_before_publish_ms_min_median_p95_max=#{stats.call(late.map { |start, _published, access, _next| (access['timestamp_ns'] - start['timestamp_ns']) / 1e6 }).inspect}"
puts "start_to_publish_ms_min_median_p95_max=#{stats.call(published_rows.map { |start, published, _access, _next| (published['timestamp_ns'] - start['timestamp_ns']) / 1e6 }).inspect}"
puts "publish_to_first_later_access_ms_min_median_p95_max=#{stats.call(published_rows.map { |_start, published, _access, next_access| (next_access['timestamp_ns'] - published['timestamp_ns']) / 1e6 if next_access }).inspect}"
