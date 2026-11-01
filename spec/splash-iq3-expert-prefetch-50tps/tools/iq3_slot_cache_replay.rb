#!/usr/bin/env ruby
# frozen_string_literal: true

# Replay ExpertSlotTrace route accesses through uniform-capacity LRU pools.
# This reports the runtime's observed ARC hit/miss events separately from the
# LRU counterfactual; neither result attributes physical device I/O or speed.

require 'json'
require 'optparse'
require 'zlib'

module IQ3SlotCacheReplay
  module_function

  def each_line(path, &block)
    if path.end_with?('.gz')
      Zlib::GzipReader.open(path) { |reader| reader.each_line(&block) }
    else
      File.open(path, 'r') { |file| file.each_line(&block) }
    end
  end

  def integer!(value, label, minimum: 0)
    unless value.is_a?(Integer) && value >= minimum
      raise "invalid #{label}: expected integer >= #{minimum}"
    end
    value
  end

  # Retain only the compact access sequence. ExpertSlotTrace can be hundreds
  # of MiB, while the fields needed for cache replay are a few integers/event.
  def parse(path)
    pools = {}
    block_pool = {}
    route_begins = {}
    accesses = []
    events = 0
    previous_sequence = -1
    ending = nil
    first = true
    seen_accesses = {}

    each_line(path) do |line|
      begin
        record = JSON.parse(line)
      rescue JSON::ParserError => e
        raise "#{path}: malformed JSON: #{e.message}"
      end
      raise "#{path}: each record must be an object" unless record.is_a?(Hash)
      raise "#{path}: record appears after end" if ending

      if first
        first = false
        raise "#{path}: missing begin/version 1" unless record['type'] == 'begin' && record['version'] == 1
        next
      end

      if record['type'] == 'end'
        ending = record
        next
      end
      raise "#{path}: event must have type=event" unless record['type'] == 'event'
      sequence = integer!(record['sequence'], 'sequence')
      raise "#{path}: nonsequential event sequence" unless sequence == previous_sequence + 1
      previous_sequence = sequence
      events += 1

      case record['kind']
      when 'pool_init'
        pool = integer!(record['pool'], 'pool')
        slots = integer!(record['slots'], 'pool slots', minimum: 1)
        arena_bytes = integer!(record['arena_bytes'], 'pool arena bytes', minimum: 1)
        blocks = record['blocks']
        unless blocks.is_a?(Array) && !blocks.empty? && blocks.all? { |b| b.is_a?(Integer) && b >= 0 }
          raise "#{path}: invalid pool block list"
        end
        raise "#{path}: duplicate pool #{pool}" if pools.key?(pool)
        blocks.each do |block|
          raise "#{path}: block #{block} appears in multiple pools" if block_pool.key?(block)
          block_pool[block] = pool
        end
        pools[pool] = { slots: slots, arena_bytes: arena_bytes, blocks: blocks }
      when 'route_begin'
        route = integer!(record['route'], 'route', minimum: 1)
        block = integer!(record['block'], 'route block')
        request = integer!(record['request'], 'request')
        cycle = integer!(record['cycle'], 'cycle')
        phase = record['phase']
        raise "#{path}: invalid route phase" unless %w[prefill decode].include?(phase)
        raise "#{path}: route #{route} has no initialized block pool" unless block_pool.key?(block)
        raise "#{path}: duplicate route #{route}" if route_begins.key?(route)
        route_begins[route] = { block: block, request: request, cycle: cycle, phase: phase }
      when 'route_hit', 'route_miss'
        route = integer!(record['route'], 'access route', minimum: 1)
        expert = integer!(record['expert'], 'expert')
        context = route_begins[route]
        raise "#{path}: #{record['kind']} refers to unknown route #{route}" unless context
        block = integer!(record['block'], 'access block')
        raise "#{path}: route/access block mismatch for route #{route}" unless block == context[:block]
        key = [route, expert]
        raise "#{path}: duplicate expert access for route #{route}" if seen_accesses[key]
        seen_accesses[key] = true
        accesses << [block_pool.fetch(block), block, expert, context[:request], context[:phase],
                     record['kind'] == 'route_miss']
      end
    end

    raise "#{path}: empty trace" if first
    raise "#{path}: missing end record" unless ending
    raise "#{path}: truncated trace cannot be replayed" unless ending['truncated'] == false
    raise "#{path}: invalid end event count" unless ending['events'] == events
    raise "#{path}: no initialized pools" if pools.empty?

    { pools: pools, block_pool: block_pool, accesses: accesses, event_count: events }
  end

  def lru_miss?(cache, key, capacity)
    index = cache.index(key)
    if index
      cache.delete_at(index)
      miss = false
    else
      miss = true
    end
    cache.unshift(key)
    cache.pop while cache.length > capacity
    miss
  end

  def replay(trace, request:, phase:, capacities:)
    raise 'request must be a nonnegative integer' unless request.is_a?(Integer) && request >= 0
    raise 'phase must be prefill or decode' unless %w[prefill decode].include?(phase)
    unless capacities.is_a?(Array) && !capacities.empty? && capacities.all? { |c| c.is_a?(Integer) && c.positive? }
      raise 'capacities must be a nonempty list of positive integers'
    end

    actual = Hash.new { |h, k| h[k] = { hits: 0, misses: 0 } }
    trace[:accesses].each do |pool, _block, _expert, req, event_phase, miss|
      next unless req == request && event_phase == phase
      actual[pool][miss ? :misses : :hits] += 1
    end
    target_accesses = actual.values.sum { |v| v[:hits] + v[:misses] }
    raise "no route accesses for request #{request} phase #{phase}" if target_accesses.zero?

    profiles = capacities.sort.uniq.map do |capacity|
      caches = Hash.new { |h, key| h[key] = [] }
      misses = Hash.new(0)
      trace[:accesses].each do |pool, block, expert, req, event_phase, _observed_miss|
        miss = lru_miss?(caches[pool], [block, expert], capacity)
        misses[pool] += 1 if miss && req == request && event_phase == phase
      end
      proxy_bytes = misses.sum do |pool, count|
        pool_info = trace[:pools].fetch(pool)
        slot_bytes = pool_info[:arena_bytes].to_f / pool_info[:slots]
        count * slot_bytes
      end
      arena_bytes = trace[:pools].values.sum do |info|
        (info[:arena_bytes].to_f / info[:slots] * capacity).round
      end
      { capacity_per_pool: capacity, lru_misses: misses.values.sum,
        slot_byte_proxy_misses: proxy_bytes.round,
        expert_arena_bytes: arena_bytes }
    end

    { request: request, phase: phase, observed_policy: 'ARC', observed_hits: actual.values.sum { |v| v[:hits] },
      observed_misses: actual.values.sum { |v| v[:misses] },
      slot_event_count: trace[:event_count], pool_count: trace[:pools].length,
      scope: 'route-event cache replay only; physical storage bytes and throughput are unknown',
      arena_byte_proxy: 'LRU misses weighted by pool arena_bytes/slots; not source-read bytes',
      lru_profiles: profiles }
  end

  def cli(argv)
    options = { capacities: [86, 92, 100, 128, 160, 192, 256, 384, 512], phase: 'decode' }
    parser = OptionParser.new do |o|
      o.banner = 'Usage: iq3_slot_cache_replay.rb --trace TRACE.jsonl[.gz] --request ID [options]'
      o.on('--trace PATH', 'Complete ExpertSlotTrace JSONL or gzip JSONL') { |v| options[:trace] = v }
      o.on('--request ID', Integer, 'Request ID to score') { |v| options[:request] = v }
      o.on('--phase NAME', %w[prefill decode], 'Scored phase (default decode)') { |v| options[:phase] = v }
      o.on('--capacities LIST', 'Comma-separated uniform slots per pool') do |v|
        options[:capacities] = v.split(',').map { |n| Integer(n, 10) }
      end
      o.on('-h', '--help', 'Show this help') { puts o; return 0 }
    end
    parser.parse!(argv)
    raise OptionParser::MissingArgument, '--trace' unless options[:trace]
    raise OptionParser::MissingArgument, '--request' unless options[:request]
    trace = parse(options[:trace])
    puts JSON.pretty_generate(replay(trace, request: options[:request], phase: options[:phase],
                                     capacities: options[:capacities]))
    0
  rescue OptionParser::ParseError, StandardError => e
    warn "iq3_slot_cache_replay: #{e.message}"
    2
  end
end

exit(IQ3SlotCacheReplay.cli(ARGV)) if $PROGRAM_NAME == __FILE__
