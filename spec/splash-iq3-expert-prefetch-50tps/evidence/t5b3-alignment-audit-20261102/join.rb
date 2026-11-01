#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'zlib'

trace = 'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz'
request = '1'
keep = %w[route_begin route_end route_miss_source slot_published read_start read_finish]
events = []
Zlib::GzipReader.open(trace) do |gzip|
  gzip.each_line do |line|
    event = JSON.parse(line)
    events << event if keep.include?(event['kind'])
  end
end

route_begins = events.select do |event|
  event['kind'] == 'route_begin' && event['request'].to_s == request && event['phase'] == 'decode'
end
route_ids = route_begins.to_h { |event| [event['route'], true] }
route_ends = events.select do |event|
  event['kind'] == 'route_end' && event['request'].to_s == request && route_ids[event['route']]
end
raise 'decode route begin/end mismatch' unless route_ends.length == route_begins.length

misses = events.select do |event|
  event['kind'] == 'route_miss_source' && event['request'].to_s == request && route_ids[event['route']]
end
published = Hash.new { |hash, key| hash[key] = [] }
events.select { |event| event['kind'] == 'slot_published' }.each do |event|
  published[[event['block'], event['pool'], event['expert']]] << event['sequence']
end

signature = lambda do |event|
  %w[block pool expert_first expert_count projection piece_from bytes speculative].map { |key| event[key] }
end
pending = Hash.new { |hash, key| hash[key] = [] }
read_jobs = []
events.sort_by { |event| event['sequence'] || -1 }.each do |event|
  key = signature.call(event)
  if event['kind'] == 'read_start'
    pending[key] << event
  elsif event['kind'] == 'read_finish' && !pending[key].empty?
    read_jobs << [pending[key].shift, event]
  end
end
raise 'unpaired read_start event(s)' unless pending.values.all?(&:empty?)

jobs_by_expert = Hash.new { |hash, key| hash[key] = [] }
read_jobs.each do |start, finish|
  first = start['expert_first']
  count = start['expert_count']
  raise 'invalid read extent' unless first.is_a?(Integer) && count.is_a?(Integer) && count.positive?
  (first...(first + count)).each do |expert|
    jobs_by_expert[[start['block'], start['pool'], expert]] << [start, finish]
  end
end

not_ready = misses.reject { |event| event['source_ready'] }
matched_extents = {}
joined = 0
extents_per_miss = []
not_ready.each do |miss|
  key = [miss['block'], miss['pool'], miss['expert']]
  publication = published[key].find { |sequence| sequence > miss['sequence'] }
  next unless publication
  jobs = jobs_by_expert[key].select do |_start, finish|
    finish['sequence'] <= publication && finish['timestamp_ns'] >= miss['timestamp_ns']
  end
  next if jobs.empty?
  joined += 1
  jobs.each { |start, _finish| matched_extents[start['sequence']] = start }
  extents_per_miss << jobs.length
end

first_ns = route_begins.map { |event| event['timestamp_ns'] }.min
last_ns = route_ends.map { |event| event['timestamp_ns'] }.max
window_reads = events.select do |event|
  event['kind'] == 'read_start' && !event['speculative'] && event['timestamp_ns'].between?(first_ns, last_ns)
end

puts "request=#{request} decode_routes=#{route_begins.length}/#{route_ends.length} source_misses=#{misses.length} source_ready=#{misses.length - not_ready.length} source_not_ready=#{not_ready.length}"
puts "not_ready_joined_to_read_extents_and_publication=#{joined}/#{not_ready.length} unmatched=#{not_ready.length - joined}"
puts "joined_unique_extents=#{matched_extents.length} joined_source_bytes=#{matched_extents.values.sum { |event| event['bytes'] }}"
puts "extents_per_joined_miss_min_median_max=#{[extents_per_miss.min, extents_per_miss.sort[extents_per_miss.length / 2], extents_per_miss.max].inspect}"
puts "decode_window_nonspec_extents=#{window_reads.length} decode_window_nonspec_bytes=#{window_reads.sum { |event| event['bytes'] }}"
