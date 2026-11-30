#!/usr/bin/env ruby
# Validates route/stage trace receipts emitted by the synthetic fixture.
require "json"

mode, path = ARGV
abort "usage: verify_stage_trace.rb off|on LOG" unless %w[off on].include?(mode) && path
lines = File.readlines(path, chomp: true)
records = { "route" => [], "stage" => [] }
lines.each do |line|
  kind = line[/\Ainkling_expert_(route|stage) /, 1]
  next unless kind
  begin
    records[kind] << JSON.parse(line.sub(/\Ainkling_expert_#{kind} /, ""))
  rescue JSON::ParserError => error
    abort "malformed #{kind} record: #{error.message}"
  end
end

if mode == "off"
  abort "expected no expert trace records, got #{records.values.sum(&:length)}" unless records.values.all?(&:empty?)
  puts "off: no expert trace records"
  exit
end

abort "trace-on fixture emitted no route records" if records["route"].empty?
abort "trace-on fixture emitted no stage records" if records["stage"].empty?
routes = {}
records["route"].each do |record|
  key = [record.fetch("store"), record.fetch("sequence")]
  abort "duplicate route record #{key.inspect}" if routes.key?(key)
  routed = record.fetch("routed")
  missing = record.fetch("missing")
  abort "route IDs are not unique" unless routed.uniq == routed
  abort "missing IDs are not a routed subset" unless (missing - routed).empty?
  routes[key] = record
end

stages = Hash.new { |hash, key| hash[key] = [] }
records["stage"].each do |record|
  key = [record.fetch("store"), record.fetch("sequence")]
  route = routes.fetch(key) { abort "stage has no matching route #{key.inspect}" }
  %w[phase block].each do |field|
    abort "stage #{field} disagrees with route #{key.inspect}" unless record.fetch(field) == route.fetch(field)
  end
  start_ns = record.fetch("start_ns")
  end_ns = record.fetch("end_ns")
  abort "invalid stage time interval #{key.inspect}" unless start_ns.is_a?(Integer) && end_ns.is_a?(Integer) && end_ns >= start_ns
  bytes = record.fetch("read_bytes")
  abort "invalid stage read byte count #{key.inspect}" unless bytes.is_a?(Integer) && bytes >= 0
  staged = record.fetch("staged")
  abort "duplicate staged expert #{key.inspect}" unless staged.uniq == staged
  abort "staged IDs are not among this route's missing experts #{key.inspect}" unless (staged - route.fetch("missing")).empty?
  stages[key] << [record.fetch("round"), staged]
end

routes.each do |key, route|
  rounds = stages.fetch(key) { abort "route has no stage records #{key.inspect}" }
  indices = rounds.map(&:first)
  abort "stage rounds are not contiguous from zero #{key.inspect}" unless indices == (0...indices.length).to_a
  matching = records["stage"].select { |record| [record.fetch("store"), record.fetch("sequence")] == key }
  declared = matching.map { |record| record.fetch("rounds") }.uniq
  abort "stage records disagree on declared round count #{key.inspect}" unless declared.length == 1
  abort "stage round exceeds declared round count #{key.inspect}" unless indices.last < declared.first
  staged = rounds.flat_map(&:last)
  abort "stages do not cover all routed misses #{key.inspect}" unless staged.sort == route.fetch("missing").sort
end
puts "on: #{routes.length} routes, #{records["stage"].length} stages validated"
