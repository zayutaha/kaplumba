#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'optparse'
require 'zlib'
require_relative 'iq3_trace_validate'

# Deterministic offline policy replay. Each request receives a fresh cache:
# per-block L1 LRU pools and one global exclusive-victim L2 LRU pool. L2 hits
# move slot identity only; this model does not charge payload-copy traffic.
module IQ3TwoTierReplay
  class ReplayError < StandardError; end

  Access = Struct.new(:block, :expert, :request, :phase, :cycle, keyword_init: true)
  Route = Struct.new(:request, :route, :block, :cycle, :phase, :demand_count,
                     :demand_seen, :ended, keyword_init: true)

  class LRU
    attr_reader :capacity

    def initialize(capacity)
      @capacity = capacity
      @entries = {}
    end

    def hit?(key)
      return false unless @entries.key?(key)

      @entries.delete(key)
      @entries[key] = true
      true
    end

    def include?(key)
      @entries.key?(key)
    end

    def delete(key)
      @entries.delete(key)
    end

    # Returns [evicted_key, incoming_dropped]. Protected resident entries are
    # never evicted. If all entries are protected, the incoming victim is
    # discarded, preserving the bounded capacity and protected residents.
    def insert(key, protected_keys: {})
      return [nil, false] if capacity.zero?

      @entries.delete(key)
      @entries[key] = true
      return [nil, false] if @entries.length <= capacity

      victim = @entries.keys.find { |candidate| !protected_keys.key?(candidate) }
      if victim.nil?
        @entries.delete(key)
        return [nil, true]
      end
      if victim == key
        @entries.delete(key)
        return [nil, true]
      end

      @entries.delete(victim)
      [victim, false]
    end
  end

  module_function

  def replay(path:, l1_slots:, l2_slots:, slot_bytes:, request: 'all', phase: 'decode',
             coverage: nil, precision: nil, seed: 42)
    validate_options!(l1_slots, l2_slots, slot_bytes, request, phase, coverage, precision, seed)
    trace_info = IQ3TraceValidate.validate(path)
    accesses, cycle_sets, block_universe = parse_route_trace(path)

    request_ids = accesses.map(&:request).uniq
    selected_requests = request == 'all' ? request_ids : request_ids.select { |id| id == request.to_s }
    raise ReplayError, "request #{request.inspect} not found in route trace" if selected_requests.empty?

    synthetic = !coverage.nil?
    per_request = selected_requests.map do |request_id|
      request_accesses = accesses.select { |access| access.request == request_id }
      sets = cycle_sets.select { |key, _| key[0] == request_id }
      universe = block_universe.select { |key, _| key[0] == request_id }
      protected_by_cycle = if synthetic
                             synthetic_predictions(sets, universe, coverage, precision, seed)
                           else
                             {}
                           end
      run_request(request_id, request_accesses, protected_by_cycle,
                  l1_slots, l2_slots, slot_bytes, phase)
    end

    aggregate = aggregate_results(per_request)
    {
      input: File.expand_path(path),
      input_records: trace_info.records,
      cache_policy: 'per-block LRU L1 + global exclusive-victim LRU L2',
      request_selection: request,
      phase_scored: phase,
      state_warmup: 'all phases of each selected request; cache reset between requests',
      l1_slots_per_block: l1_slots,
      l2_slots: l2_slots,
      slot_bytes: slot_bytes,
      prediction_mode: synthetic ? 'synthetic_coverage_precision' : 'none',
      prediction: synthetic ? {
        requested_coverage: coverage, requested_precision: precision, seed: seed,
        note: 'offline synthetic candidates sampled from next-cycle routes; not a live predictor'
      } : nil,
      results: per_request,
      totals: aggregate,
      limitations: [
        'logical slot bytes only; no per-layout arena sizing',
        'L2 hit is modeled as a zero-copy slot claim; no SSD, staging, repack, deadline, lease, or GPU timing cost',
        'synthetic protection uses future trace routes and is not evidence for live predictor quality'
      ]
    }
  end

  def parse_route_trace(path)
    accesses = []
    routes = {}
    cycle_sets = Hash.new { |hash, key| hash[key] = [] }
    block_universe = Hash.new { |hash, key| hash[key] = {} }

    open_trace(path) do |input|
      input.each_line.with_index(1) do |line, line_number|
        row = JSON.parse(line)
        next unless row['type'] == 'event'

        kind = row['kind']
        next unless %w[route_begin route_hit route_miss route_miss_source route_end].include?(kind)

        route = required_scalar(row, 'route', path, line_number)
        request = required_scalar(row, 'request', path, line_number).to_s
        route_key = [request, route.to_s]

        case kind
        when 'route_begin'
          if routes.key?(route_key)
            fail_input(path, line_number, "duplicate route_begin for request=#{request} route=#{route}")
          end
          block = required_nonnegative_integer(row, 'block', path, line_number)
          cycle = required_nonnegative_integer(row, 'cycle', path, line_number)
          phase = row['phase']
          unless phase.is_a?(String) && !phase.empty?
            fail_input(path, line_number, 'route_begin phase must be a non-empty string')
          end
          routes[route_key] = Route.new(request: request, route: route.to_s,
                                        block: block, cycle: cycle, phase: phase,
                                        demand_count: nil, demand_seen: 0, ended: false)
        when 'route_end'
          context = route_context(routes, route_key, path, line_number)
          check_context_fields(row, context, path, line_number)
          if context.ended
            fail_input(path, line_number, "duplicate route_end for request=#{request} route=#{route}")
          end
          count = required_nonnegative_integer(row, 'demand_count', path, line_number)
          if count != context.demand_seen
            fail_input(path, line_number,
                       "route_end demand_count=#{count}, observed #{context.demand_seen} route demands")
          end
          context.demand_count = count
          context.ended = true
        when 'route_hit', 'route_miss', 'route_miss_source'
          context = route_context(routes, route_key, path, line_number)
          check_context_fields(row, context, path, line_number)
          if context.ended
            fail_input(path, line_number, "#{kind} appears after route_end")
          end
          next if kind == 'route_miss_source'

          expert = required_nonnegative_integer(row, 'expert', path, line_number)
          context.demand_seen += 1
          access = Access.new(block: context.block, expert: expert, request: request,
                              phase: context.phase, cycle: context.cycle)
          accesses << access
          cycle_sets[[request, context.block, context.cycle]] << expert
          block_universe[[request, context.block]][expert] = true
        end
      rescue JSON::ParserError => e
        fail_input(path, line_number, "invalid JSON: #{e.message}")
      end
    end

    routes.each_value do |context|
      next if context.ended

      raise ReplayError, "#{path}: route_begin missing route_end for request=#{context.request} route=#{context.route}"
    end
    raise ReplayError, "#{path}: no route_hit/route_miss demand records found" if accesses.empty?
    [accesses, cycle_sets, block_universe]
  rescue Zlib::Error, IOError, SystemCallError => e
    raise ReplayError, "#{path}: #{e.class}: #{e.message}"
  end

  def run_request(request_id, accesses, protected_by_cycle, l1_slots, l2_slots, slot_bytes, phase)
    blocks = accesses.map(&:block).uniq
    l1 = blocks.to_h { |block| [block, LRU.new(l1_slots)] }
    l2 = LRU.new(l2_slots)
    counters = Hash.new(0)

    accesses.each do |access|
      scored = phase == 'all' || access.phase == phase
      counters[:state_warmup_accesses] += 1 unless scored
      counters[:simulated_accesses] += 1
      key = [access.block, access.expert]
      block_l1 = l1.fetch(access.block)
      if block_l1.hit?(key)
        counters[:l1_hits] += 1 if scored
        next
      end

      counters[:l1_misses] += 1 if scored
      if l2.include?(key)
        l2.delete(key)
        counters[:l2_hits] += 1 if scored
      else
        counters[:ssd_misses] += 1 if scored
      end

      victim, = block_l1.insert(key)
      next unless victim

      counters[:l1_evictions] += 1 if scored
      protected = protected_by_cycle.fetch([access.cycle, access.block], {})
      evicted, incoming_dropped = l2.insert(victim, protected_keys: protected)
      counters[:l2_evictions] += 1 if evicted && scored
      counters[:protected_insert_drops] += 1 if incoming_dropped && scored
    end

    scored_accesses = counters[:l1_hits] + counters[:l1_misses]
    block_count = blocks.length
    {
      request: request_id,
      blocks: block_count,
      scored_accesses: scored_accesses,
      simulated_accesses: counters[:simulated_accesses],
      state_warmup_accesses: counters[:state_warmup_accesses],
      l1_hits: counters[:l1_hits],
      l1_misses: counters[:l1_misses],
      l2_hits: counters[:l2_hits],
      ssd_misses: counters[:ssd_misses],
      l1_evictions: counters[:l1_evictions],
      l2_evictions: counters[:l2_evictions],
      protected_insert_drops: counters[:protected_insert_drops],
      l1_bytes: block_count * l1_slots * slot_bytes,
      l2_bytes: l2_slots * slot_bytes,
      total_cache_bytes: (block_count * l1_slots + l2_slots) * slot_bytes,
      ssd_bytes_estimate: counters[:ssd_misses] * slot_bytes,
      l2_hit_rate_of_l1_misses: counters[:l1_misses].zero? ? nil :
        counters[:l2_hits].to_f / counters[:l1_misses]
    }
  end

  def synthetic_predictions(cycle_sets, block_universe, coverage, precision, seed)
    rng = Random.new(seed)
    protected = Hash.new { |hash, key| hash[key] = {} }
    cycle_sets.each do |(request, block, cycle), _current_experts|
      next_experts = cycle_sets[[request, block, cycle + 1]]
      next if next_experts.nil? || next_experts.empty?

      actual = next_experts.uniq
      true_count = (actual.length * coverage).round
      true_candidates = actual.sample(true_count, random: rng)
      false_count = precision == 1.0 || true_count.zero? ? 0 :
        (true_count * (1.0 - precision) / precision).round
      pool = block_universe.fetch([request, block], {}).keys - actual
      if false_count > pool.length
        raise ReplayError,
              "synthetic precision needs #{false_count} false experts but request=#{request} block=#{block} has only #{pool.length} observed candidates"
      end
      false_candidates = pool.sample(false_count, random: rng)
      target = protected[[cycle, block]]
      (true_candidates + false_candidates).each { |expert| target[[block, expert]] = true }
    end
    protected
  end

  def aggregate_results(results)
    numeric = %i[scored_accesses simulated_accesses state_warmup_accesses l1_hits l1_misses
                 l2_hits ssd_misses l1_evictions l2_evictions protected_insert_drops ssd_bytes_estimate]
    numeric.to_h { |key| [key, results.sum { |row| row.fetch(key) }] }
  end

  def validate_options!(l1_slots, l2_slots, slot_bytes, request, phase, coverage, precision, seed)
    raise ReplayError, 'l1_slots must be a positive integer' unless l1_slots.is_a?(Integer) && l1_slots.positive?
    raise ReplayError, 'l2_slots must be a non-negative integer' unless l2_slots.is_a?(Integer) && l2_slots >= 0
    raise ReplayError, 'slot_bytes must be a positive integer' unless slot_bytes.is_a?(Integer) && slot_bytes.positive?
    raise ReplayError, 'request must be a non-empty id or "all"' unless request.is_a?(String) && !request.empty?
    raise ReplayError, 'phase must be prefill, decode, or all' unless %w[prefill decode all].include?(phase)
    if coverage.nil? != precision.nil?
      raise ReplayError, 'coverage and precision must be supplied together'
    end
    if !coverage.nil?
      raise ReplayError, 'coverage must be finite and between 0 and 1' unless coverage.finite? && coverage.between?(0.0, 1.0)
      raise ReplayError, 'precision must be finite and in (0, 1]' unless precision.finite? && precision.positive? && precision <= 1.0
    end
    raise ReplayError, 'seed must be an integer' unless seed.is_a?(Integer)
  end

  def route_context(routes, key, path, line)
    routes[key] || fail_input(path, line, "route event without route_begin (request=#{key[0]} route=#{key[1]})")
  end

  def check_context_fields(row, context, path, line)
    { 'block' => context.block, 'cycle' => context.cycle }.each do |field, expected|
      next unless row.key?(field)
      fail_input(path, line, "#{field} does not match route_begin") unless row[field] == expected
    end
    if row.key?('phase') && row['phase'] != context.phase
      fail_input(path, line, 'phase does not match route_begin')
    end
  end

  def required_scalar(row, field, path, line)
    value = row[field]
    unless value.is_a?(String) || value.is_a?(Integer)
      fail_input(path, line, "#{field} must be a string or integer")
    end
    value
  end

  def required_nonnegative_integer(row, field, path, line)
    value = row[field]
    unless value.is_a?(Integer) && value >= 0
      fail_input(path, line, "#{field} must be a non-negative integer")
    end
    value
  end

  def open_trace(path)
    if path.to_s.end_with?('.gz')
      Zlib::GzipReader.open(path) { |gzip| yield gzip }
    else
      File.open(path, 'rb') { |file| yield file }
    end
  end
  private_class_method :open_trace

  def fail_input(path, line, message)
    raise ReplayError, "#{path}:#{line}: #{message}"
  end
  private_class_method :fail_input
end

if $PROGRAM_NAME == __FILE__
  options = { request: 'all', phase: 'decode', coverage: nil, precision: nil, seed: 42 }
  parser = OptionParser.new do |opts|
    opts.banner = 'Usage: iq3_two_tier_replay.rb TRACE.jsonl[.gz] --l1-slots N --l2-slots N --slot-bytes N [options]'
    opts.on('--l1-slots N', Integer, 'L1 slots per block (required; >0)') { |v| options[:l1_slots] = v }
    opts.on('--l2-slots N', Integer, 'Global L2 slots (required; >=0)') { |v| options[:l2_slots] = v }
    opts.on('--slot-bytes N', Integer, 'Logical bytes per expert slot (required; >0)') { |v| options[:slot_bytes] = v }
    opts.on('--request ID', 'Request id to score, or all (default: all)') { |v| options[:request] = v }
    opts.on('--phase NAME', %w[prefill decode all], 'Phase to score; all phases warm cache (default: decode)') { |v| options[:phase] = v }
    opts.on('--coverage FLOAT', Float, 'Synthetic next-cycle coverage (requires --precision)') { |v| options[:coverage] = v }
    opts.on('--precision FLOAT', Float, 'Synthetic predictor precision (requires --coverage)') { |v| options[:precision] = v }
    opts.on('--seed N', Integer, 'Synthetic predictor seed (default: 42)') { |v| options[:seed] = v }
    opts.on('-h', '--help', 'Show help') { puts opts; exit 0 }
  end

  begin
    parser.parse!
    raise IQ3TwoTierReplay::ReplayError, parser.to_s unless ARGV.length == 1
    %i[l1_slots l2_slots slot_bytes].each do |field|
      raise IQ3TwoTierReplay::ReplayError, "--#{field.to_s.tr('_', '-')} is required" unless options.key?(field)
    end
    result = IQ3TwoTierReplay.replay(path: ARGV.fetch(0), **options)
    puts JSON.pretty_generate(result)
  rescue OptionParser::ParseError, IQ3TwoTierReplay::ReplayError, IQ3TraceValidate::InvalidTrace => e
    warn e.message
    exit 2
  end
end
