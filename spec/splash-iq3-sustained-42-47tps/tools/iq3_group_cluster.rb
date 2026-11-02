#!/usr/bin/env ruby
# frozen_string_literal: true

# Exploratory pair-group analysis for the existing ExpertStore slot-event
# JSONL/JSONL.GZ trace. Pairing is confined to each observed [block, pool]
# partition; pool is the trace's ExpertStore arena/layout partition.
#
# This reports uncached source-read amplification only. It does not model L1/L2
# hits, SSD timing, speculation, or a stored sidecar, so it is not a 42/47 gate.

require 'json'
require 'optparse'
require 'set'
require 'zlib'

module IQ3GroupCluster
  module_function

  DEFAULT_REQUEST = '1'
  DEFAULT_EXPERT_BYTES = 2_100_000
  DEFAULT_MIN_PARTNER_USE = 0.0

  def fail_input(message)
    raise ArgumentError, message
  end

  def positive_integer(value, name)
    parsed = value.is_a?(Integer) ? value : Integer(value, 10)
    fail_input("#{name} must be a positive integer") unless parsed.positive?
    parsed
  rescue ArgumentError, TypeError
    fail_input("#{name} must be a positive integer")
  end

  def open_trace(path)
    if path.end_with?('.gz')
      Zlib::GzipReader.open(path) { |input| yield input }
    else
      File.open(path, 'r') { |input| yield input }
    end
  end

  # Read existing ExpertStore slot-event records and group routed expert sets
  # by request, phase, block, pool and cycle. A pool is kept in the key to
  # prevent pairs from crossing observed arena/layout partitions.
  def load_route_sets(path, request: DEFAULT_REQUEST)
    header = nil
    footer = nil
    event_count = 0
    pools = {}
    route_context = {}
    sets = Hash.new { |hash, key| hash[key] = Set.new }
    line_number = 0
    ended = false

    open_trace(path) do |input|
      input.each_line do |line|
        line_number += 1
        fail_input("#{path}:#{line_number}: content after end record") if ended
        record = begin
          JSON.parse(line)
        rescue JSON::ParserError => error
          fail_input("#{path}:#{line_number}: invalid JSON: #{error.message}")
        end
        fail_input("#{path}:#{line_number}: record must be an object") unless record.is_a?(Hash)

        if line_number == 1
          fail_input("#{path}: first record must be a begin header") unless record['type'] == 'begin'
          header = record
          next
        end

        case record['type']
        when 'event'
          event_count += 1
          kind = record['kind']
          case kind
          when 'pool_init'
            pool = required_integer(record, 'pool', path, line_number)
            fail_input("#{path}:#{line_number}: duplicate pool_init #{pool}") if pools.key?(pool)
            blocks = record['blocks']
            fail_input("#{path}:#{line_number}: pool_init blocks must be a non-empty array") unless blocks.is_a?(Array) && !blocks.empty?
            pools[pool] = blocks.map { |block| nonnegative_integer(block, 'blocks[]', path, line_number) }.to_set
          when 'route_begin'
            route = required_integer(record, 'route', path, line_number)
            fail_input("#{path}:#{line_number}: duplicate route_begin #{route}") if route_context.key?(route)
            block = nonnegative_integer(record['block'], 'block', path, line_number)
            pool = nonnegative_integer(record['pool'], 'pool', path, line_number)
            cycle = nonnegative_integer(record['cycle'], 'cycle', path, line_number)
            fail_input("#{path}:#{line_number}: route block is not a member of pool") unless
              pools.fetch(pool, Set.new).include?(block)
            phase = record['phase']
            fail_input("#{path}:#{line_number}: phase must be a string") unless phase.is_a?(String)
            route_context[route] = {
              block: block, pool: pool, cycle: cycle,
              request: record['request'].to_s, phase: phase
            }
          when 'route_hit', 'route_miss'
            route = required_integer(record, 'route', path, line_number)
            context = route_context[route]
            fail_input("#{path}:#{line_number}: #{kind} has no matching route_begin") unless context
            block = nonnegative_integer(record['block'], 'block', path, line_number)
            pool = nonnegative_integer(record['pool'], 'pool', path, line_number)
            fail_input("#{path}:#{line_number}: route block/pool differs from route_begin") unless
              [block, pool] == [context[:block], context[:pool]]
            expert = nonnegative_integer(record['expert'], 'expert', path, line_number)
            if context[:request] == request.to_s && context[:phase] == 'decode'
              sets[[block, pool, context[:cycle]]] << expert
            end
          when 'route_end'
            route = required_integer(record, 'route', path, line_number)
            fail_input("#{path}:#{line_number}: route_end has no matching route_begin") unless route_context.key?(route)
            route_context.delete(route)
          end
        when 'end'
          footer = record
          ended = true
        else
          fail_input("#{path}:#{line_number}: unexpected record type #{record['type'].inspect}")
        end
      end
    end

    fail_input("#{path}: empty trace") unless header
    fail_input("#{path}: missing end footer") unless footer
    fail_input("#{path}: end footer must be the last record") unless ended
    fail_input("#{path}: trace is marked truncated") unless footer['truncated'] == false
    fail_input("#{path}: end event count is missing or incorrect") unless footer['events'] == event_count
    fail_input("#{path}: no matching request=#{request} decode route sets") if sets.empty?
    fail_input("#{path}: trace contains unclosed routes") unless route_context.empty?

    sets.transform_values { |experts| experts.to_a.sort }
  rescue Zlib::GzipFile::Error, Zlib::Error => error
    fail_input("#{path}: invalid gzip stream: #{error.message}")
  end

  def required_integer(record, key, path, line_number)
    value = record[key]
    fail_input("#{path}:#{line_number}: #{key} must be an integer") unless value.is_a?(Integer)
    value
  end

  def nonnegative_integer(value, name, path, line_number)
    fail_input("#{path}:#{line_number}: #{name} must be a non-negative integer") unless
      value.is_a?(Integer) && value >= 0
    value
  end

  def pair_candidates(cycles)
    frequencies = Hash.new(0)
    cooccurrences = Hash.new(0)
    cycles.each_value do |experts|
      experts.each { |expert| frequencies[expert] += 1 }
      experts.combination(2) { |a, b| cooccurrences[[a, b]] += 1 }
    end

    cooccurrences.map do |(a, b), together|
      total_member_cycles = frequencies.fetch(a) + frequencies.fetch(b)
      partner_use = 2.0 * together / total_member_cycles
      union_cycles = frequencies.fetch(a) + frequencies.fetch(b) - together
      {
        expert_a: a,
        expert_b: b,
        co_routed_cycles: together,
        cycles_a: frequencies.fetch(a),
        cycles_b: frequencies.fetch(b),
        partner_use_fraction: partner_use,
        pair_read_amplification: 2.0 * union_cycles / total_member_cycles
      }
    end.sort_by do |candidate|
      [-candidate[:partner_use_fraction], -candidate[:co_routed_cycles],
       candidate[:expert_a], candidate[:expert_b]]
    end
  end

  def select_pairs(candidates, min_partner_use: DEFAULT_MIN_PARTNER_USE)
    threshold = Float(min_partner_use)
    fail_input('minimum partner use must be between 0 and 1') unless threshold.between?(0.0, 1.0)
    used = Set.new
    candidates.each_with_object([]) do |candidate, selected|
      next if candidate[:partner_use_fraction] < threshold
      a = candidate[:expert_a]
      b = candidate[:expert_b]
      next if used.include?(a) || used.include?(b)

      selected << candidate
      used << a << b
    end
  end

  def analyze_partition(cycles, expert_bytes:, min_partner_use: DEFAULT_MIN_PARTNER_USE)
    candidates = pair_candidates(cycles)
    pairs = select_pairs(candidates, min_partner_use: min_partner_use)
    observed = cycles.values.flatten.uniq.sort
    paired = pairs.flat_map { |pair| [pair[:expert_a], pair[:expert_b]] }.to_set
    singles = observed.reject { |expert| paired.include?(expert) }

    useful_instances = 0
    read_units = 0
    pair_both_cycles = 0
    pair_either_cycles = 0
    cycles.each_value do |experts|
      expert_set = experts.to_set
      useful_instances += expert_set.length
      pairs.each do |pair|
        a = expert_set.include?(pair[:expert_a])
        b = expert_set.include?(pair[:expert_b])
        next unless a || b

        read_units += 2
        pair_either_cycles += 1
        pair_both_cycles += 1 if a && b
      end
      read_units += singles.count { |expert| expert_set.include?(expert) }
    end

    useful_bytes = useful_instances * expert_bytes
    estimated_source_read_bytes = read_units * expert_bytes
    {
      route_sets: cycles.length,
      observed_experts: observed.length,
      useful_expert_instances: useful_instances,
      useful_bytes: useful_bytes,
      estimated_source_read_bytes: estimated_source_read_bytes,
      read_amplification: useful_bytes.zero? ? 1.0 : estimated_source_read_bytes.to_f / useful_bytes,
      pair_count: pairs.length,
      unpaired_experts: singles,
      pair_demand_cycles: pair_either_cycles,
      pair_both_cycles: pair_both_cycles,
      pair_both_given_any_fraction: pair_either_cycles.zero? ? 0.0 : pair_both_cycles.to_f / pair_either_cycles,
      min_partner_use: Float(min_partner_use),
      pairs: pairs,
      top_candidates: candidates.first(20)
    }
  end

  def analyze(route_sets, request: DEFAULT_REQUEST, expert_bytes: DEFAULT_EXPERT_BYTES,
              min_partner_use: DEFAULT_MIN_PARTNER_USE)
    expert_bytes = positive_integer(expert_bytes, 'expert bytes')
    partitions = Hash.new { |hash, key| hash[key] = {} }
    route_sets.each do |(block, pool, cycle), experts|
      partitions[[block, pool]][cycle] = experts
    end

    results = partitions.sort_by { |(block, pool), _cycles| [block, pool] }.map do |(block, pool), cycles|
      {
        block: block,
        pool: pool,
        **analyze_partition(cycles, expert_bytes: expert_bytes,
                            min_partner_use: min_partner_use)
      }
    end

    totals = results.each_with_object(Hash.new(0)) do |row, sum|
      %i[route_sets observed_experts useful_expert_instances useful_bytes estimated_source_read_bytes
         pair_count pair_demand_cycles pair_both_cycles].each do |field|
        sum[field] += row[field]
      end
    end
    totals[:read_amplification] = totals[:useful_bytes].zero? ? 1.0 :
      totals[:estimated_source_read_bytes].to_f / totals[:useful_bytes]
    totals[:pair_both_given_any_fraction] = totals[:pair_demand_cycles].zero? ? 0.0 :
      totals[:pair_both_cycles].to_f / totals[:pair_demand_cycles]

    {
      schema: 'iq3-group-cluster-v1',
      status: 'exploratory_uncached_source_read_estimate',
      request: request.to_s,
      expert_bytes_proxy: expert_bytes,
      minimum_partner_use: Float(min_partner_use),
      grouping: 'deterministic greedy matching by descending partner-use fraction, then joint cycles and expert IDs; separate [block,pool] partitions; each pool_init block list is enforced',
      byte_model: 'one source group read costs two expert payloads when either paired expert is used; singleton expert reads cost one payload; cache hits, retries, prefetch and physical SSD behavior are not modeled',
      totals: totals,
      partitions: results
    }
  end

  def cli(argv)
    options = {
      request: DEFAULT_REQUEST,
      expert_bytes: DEFAULT_EXPERT_BYTES,
      min_partner_use: DEFAULT_MIN_PARTNER_USE
    }
    parser = OptionParser.new do |opts|
      opts.banner = 'Usage: ruby iq3_group_cluster.rb TRACE.jsonl[.gz] [options]'
      opts.on('--request ID', 'Request ID to analyze (default: 1)') { |value| options[:request] = value }
      opts.on('--expert-bytes N', Integer, 'Per-expert payload byte proxy (default: 2100000)') do |value|
        options[:expert_bytes] = value
      end
      opts.on('--min-partner-use F', Float, 'Only pair experts with at least this partner-use fraction (default: 0)') do |value|
        options[:min_partner_use] = value
      end
      opts.on('-h', '--help', 'Show this help') do
        puts opts
        return 0
      end
    end
    parser.parse!(argv)
    path = argv.shift
    fail_input(parser.to_s) unless path && argv.empty?
    routes = load_route_sets(path, request: options[:request])
    puts JSON.pretty_generate(analyze(routes, request: options[:request],
                                     expert_bytes: options[:expert_bytes],
                                     min_partner_use: options[:min_partner_use]))
    0
  rescue ArgumentError, OptionParser::ParseError, Errno::ENOENT, Zlib::Error => error
    warn "iq3_group_cluster: #{error.message}"
    2
  end
end

exit(IQ3GroupCluster.cli(ARGV)) if $PROGRAM_NAME == __FILE__
