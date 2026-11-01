#!/usr/bin/env ruby
# frozen_string_literal: true

# Perfect-information cache-replacement diagnostics over ExpertSlotTrace.
# Results bound only the selected route-event trace; they are not physical
# source reads, service schedules, or throughput.

require 'json'
require 'optparse'
require_relative 'iq3_slot_cache_replay'

module IQ3BeladyCacheBound
  module_function

  def misses(keys, capacity, warm_keys: [])
    unless capacity.is_a?(Integer) && capacity.positive?
      raise 'capacity must be a positive integer'
    end
    unless keys.is_a?(Array)
      raise 'keys must be an array'
    end
    unless warm_keys.is_a?(Array)
      raise 'warm keys must be an array'
    end
    return 0 if keys.empty?

    next_use = Array.new(keys.length, Float::INFINITY)
    next_at = {}
    (keys.length - 1).downto(0) do |index|
      key = keys[index]
      next_use[index] = next_at.fetch(key, Float::INFINITY)
      next_at[key] = index
    end

    cache = {}
    warm_keys.uniq.first(capacity).each do |key|
      cache[key] = next_at.fetch(key, Float::INFINITY)
    end

    count = 0
    keys.each_with_index do |key, index|
      future = next_use[index]
      if cache.key?(key)
        cache[key] = future
        next
      end

      count += 1
      cache.delete(cache.max_by { |_resident, next_index| next_index }.first) if cache.length >= capacity
      cache[key] = future
    end
    count
  end

  def replay(trace, request:, phase:, capacities:)
    unless request.is_a?(Integer) && request >= 0
      raise 'request must be a nonnegative integer'
    end
    unless %w[prefill decode].include?(phase)
      raise 'phase must be prefill or decode'
    end
    unless capacities.is_a?(Array) && !capacities.empty? && capacities.all? { |value| value.is_a?(Integer) && value.positive? }
      raise 'capacities must be a nonempty list of positive integers'
    end

    target = Hash.new { |hash, pool| hash[pool] = [] }
    trace[:accesses].each do |pool, block, expert, event_request, event_phase, observed_miss|
      target[pool] << { key: [block, expert], score: event_request == request && event_phase == phase,
                        observed_miss: observed_miss }
    end

    profiles = capacities.uniq.sort.map do |capacity|
      oracle_misses = 0
      warm_misses = 0
      scored_accesses = 0
      proxy_bytes = 0.0
      warm_proxy_bytes = 0.0
      pool_results = {}

      target.each do |pool, events|
        keys = events.map { |event| event[:key] }
        scores = events.map { |event| event[:score] }
        scored_keys = []
        keys.each_with_index { |key, index| scored_keys << key if scores[index] }
        # The target-only replay excludes prefix/prefill accesses from its
        # score and grants the cache a free prefill of the first K unique
        # scored keys. This is intentionally more optimistic than causal use.
        target_sequence = scored_keys
        warm_count = misses(target_sequence, capacity, warm_keys: target_sequence.uniq.first(capacity))

        info = trace[:pools].fetch(pool)
        slot_bytes = info[:arena_bytes].to_f / info[:slots]
        # Global Belady's scored misses need the score flag at each event. Run
        # the cache once more with per-access scoring so off-target accesses
        # still shape the hindsight state without entering the result.
        global_scored = scored_miss_count(keys, scores, capacity)
        oracle_misses += global_scored
        warm_misses += warm_count
        scored_accesses += scores.count(true)
        proxy_bytes += global_scored * slot_bytes
        warm_proxy_bytes += warm_count * slot_bytes
        pool_results[pool] = { blocks: info[:blocks], scored_accesses: scores.count(true),
                               full_trace_scored_misses: global_scored,
                               free_warmup_misses: warm_count,
                               slot_bytes: slot_bytes.round,
                               full_trace_proxy_bytes: (global_scored * slot_bytes).round,
                               free_warmup_proxy_bytes: (warm_count * slot_bytes).round }
      end

      { capacity_per_pool: capacity, arena_bytes: trace[:pools].values.sum do |info|
          (info[:arena_bytes].to_f / info[:slots] * capacity).round
        end,
        scored_accesses: scored_accesses,
        full_trace_belady_misses: oracle_misses,
        full_trace_belady_proxy_bytes: proxy_bytes.round,
        free_warmup_belady_misses: warm_misses,
        free_warmup_belady_proxy_bytes: warm_proxy_bytes.round,
        per_pool: pool_results }
    end

    actual = IQ3SlotCacheReplay.replay(trace, request: request, phase: phase, capacities: [capacities.min])
    observed_counts = Hash.new(0)
    target.each do |pool, events|
      observed_counts[pool] = events.count { |event| event[:score] && event[:observed_miss] }
    end
    observed_proxy = observed_counts.sum do |pool, count|
      info = trace[:pools].fetch(pool)
      count * info[:arena_bytes].to_f / info[:slots]
    end

    { request: request, phase: phase, pool_count: trace[:pools].length,
      observed_policy: 'ARC', observed_arc_misses: observed_counts.values.sum,
      observed_arc_proxy_bytes: observed_proxy.round,
      uniform_lru_profiles: actual[:lru_profiles],
      scope: 'route-event replacement diagnostic only; Belady uses future knowledge; free-warmup additionally preloads the scored request first K unique keys per pool at zero measured cost; neither reports physical source reads or throughput',
      profiles: profiles }
  end

  # Farthest-next-use replacement across the full event sequence; only accesses
  # whose score flag is set contribute to the reported miss count.
  def scored_miss_count(keys, scores, capacity)
    raise 'score flags must match keys' unless scores.length == keys.length
    return 0 if keys.empty?

    next_use = Array.new(keys.length, Float::INFINITY)
    next_at = {}
    (keys.length - 1).downto(0) do |index|
      key = keys[index]
      next_use[index] = next_at.fetch(key, Float::INFINITY)
      next_at[key] = index
    end
    cache = {}
    count = 0
    keys.each_with_index do |key, index|
      future = next_use[index]
      if cache.key?(key)
        cache[key] = future
        next
      end
      count += 1 if scores[index]
      cache.delete(cache.max_by { |_resident, next_index| next_index }.first) if cache.length >= capacity
      cache[key] = future
    end
    count
  end

  def cli(argv)
    options = { capacities: [86], phase: 'decode' }
    parser = OptionParser.new do |o|
      o.banner = 'Usage: iq3_belady_cache_bound.rb --trace TRACE.jsonl[.gz] --request ID [options]'
      o.on('--trace PATH', 'Complete ExpertSlotTrace JSONL or gzip JSONL') { |value| options[:trace] = value }
      o.on('--request ID', Integer, 'Request whose accesses are scored') { |value| options[:request] = value }
      o.on('--phase NAME', %w[prefill decode], 'Scored phase (default decode)') { |value| options[:phase] = value }
      o.on('--capacities LIST', 'Comma-separated slots per pool') do |value|
        options[:capacities] = value.split(',').map { |number| Integer(number, 10) }
      end
      o.on('-h', '--help', 'Show this help') { puts o; return 0 }
    end
    parser.parse!(argv)
    raise OptionParser::MissingArgument, '--trace' unless options[:trace]
    raise OptionParser::MissingArgument, '--request' unless options[:request]
    trace = IQ3SlotCacheReplay.parse(options[:trace])
    puts JSON.pretty_generate(replay(trace, request: options[:request], phase: options[:phase],
                                     capacities: options[:capacities]))
    0
  rescue OptionParser::ParseError, StandardError => e
    warn "iq3_belady_cache_bound: #{e.message}"
    2
  end
end

exit(IQ3BeladyCacheBound.cli(ARGV)) if $PROGRAM_NAME == __FILE__
