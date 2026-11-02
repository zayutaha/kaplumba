#!/usr/bin/env ruby
# frozen_string_literal: true

# Replay existing ExpertStore slot-event traces against an iq3-group-cluster-v1
# grouping report. One global LRU is counted in expert-payload slots; pair
# groups consume two slots and singleton groups one. It does not model the
# runtime's per-block L1 reservations. A cache miss reads the full group
# payload, with no padding. This is an offline source-byte model only.

require 'json'
require 'optparse'
require 'set'
require 'zlib'

module IQ3GroupReplay
  module_function

  def fail_input(message)
    raise ArgumentError, message
  end

  def nonnegative_integer(value, name, source)
    fail_input("#{source}: #{name} must be a non-negative integer") unless
      value.is_a?(Integer) && value >= 0
    value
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

  def load_group_map(path)
    report = begin
      JSON.parse(File.read(path))
    rescue JSON::ParserError => error
      fail_input("#{path}: invalid group-map JSON: #{error.message}")
    end
    fail_input("#{path}: group map must be an object") unless report.is_a?(Hash)
    fail_input("#{path}: unsupported group-map schema") unless report['schema'] == 'iq3-group-cluster-v1'

    expert_bytes = positive_integer(report['expert_bytes_proxy'], 'group-map expert_bytes_proxy')
    partitions = report['partitions']
    fail_input("#{path}: partitions must be a non-empty array") unless partitions.is_a?(Array) && !partitions.empty?

    by_key = {}
    partitions.each_with_index do |partition, index|
      source = "#{path}:partition[#{index}]"
      fail_input("#{source} must be an object") unless partition.is_a?(Hash)
      block = nonnegative_integer(partition['block'], 'block', source)
      pool = nonnegative_integer(partition['pool'], 'pool', source)
      key = [block, pool]
      fail_input("#{source}: duplicate block/pool partition") if by_key.key?(key)

      pairs = partition['pairs']
      singles = partition['unpaired_experts']
      fail_input("#{source}: pairs must be an array") unless pairs.is_a?(Array)
      fail_input("#{source}: unpaired_experts must be an array") unless singles.is_a?(Array)
      expert_to_group = {}
      groups = []

      pairs.each_with_index do |pair, pair_index|
        pair_source = "#{source}:pairs[#{pair_index}]"
        fail_input("#{pair_source} must be an object") unless pair.is_a?(Hash)
        a = nonnegative_integer(pair['expert_a'], 'expert_a', pair_source)
        b = nonnegative_integer(pair['expert_b'], 'expert_b', pair_source)
        fail_input("#{pair_source}: pair members must be different") if a == b
        members = [a, b].sort
        group = { key: [block, pool, members], block: block, pool: pool,
                  members: members, kind: 'pair' }
        members.each do |expert|
          fail_input("#{pair_source}: expert #{expert} appears in more than one group") if expert_to_group.key?(expert)
          expert_to_group[expert] = group
        end
        groups << group
      end

      singles.each_with_index do |expert, single_index|
        expert = nonnegative_integer(expert, "unpaired_experts[#{single_index}]", source)
        fail_input("#{source}: expert #{expert} appears in more than one group") if expert_to_group.key?(expert)
        group = { key: [block, pool, [expert]], block: block, pool: pool,
                  members: [expert], kind: 'singleton' }
        expert_to_group[expert] = group
        groups << group
      end

      by_key[key] = { block: block, pool: pool, groups: groups,
                      expert_to_group: expert_to_group }
    end

    { schema: report['schema'], expert_bytes: expert_bytes, partitions: by_key }
  end

  # Return complete decode route sets in the order their route_end event was
  # observed. Duplicate route fragments for the same cycle/block are unioned.
  def load_route_sets(path, request: '1')
    header = nil
    footer = nil
    ended = false
    line_number = 0
    event_count = 0
    pools = {}
    route_contexts = {}
    route_experts = Hash.new { |hash, key| hash[key] = Set.new }
    cycle_sets = {}
    block_pool = {}

    open_trace(path) do |input|
      input.each_line do |line|
        line_number += 1
        fail_input("#{path}:#{line_number}: content after end footer") if ended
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
          case record['kind']
          when 'pool_init'
            pool = nonnegative_integer(record['pool'], 'pool', "#{path}:#{line_number}")
            fail_input("#{path}:#{line_number}: duplicate pool_init #{pool}") if pools.key?(pool)
            blocks = record['blocks']
            fail_input("#{path}:#{line_number}: pool_init blocks must be a non-empty array") unless
              blocks.is_a?(Array) && !blocks.empty?
            pools[pool] = blocks.map do |block|
              nonnegative_integer(block, 'blocks[]', "#{path}:#{line_number}")
            end.to_set
          when 'route_begin'
            route = nonnegative_integer(record['route'], 'route', "#{path}:#{line_number}")
            fail_input("#{path}:#{line_number}: duplicate route_begin #{route}") if route_contexts.key?(route)
            block = nonnegative_integer(record['block'], 'block', "#{path}:#{line_number}")
            pool = nonnegative_integer(record['pool'], 'pool', "#{path}:#{line_number}")
            cycle = nonnegative_integer(record['cycle'], 'cycle', "#{path}:#{line_number}")
            fail_input("#{path}:#{line_number}: route block is not a member of pool") unless
              pools.fetch(pool, Set.new).include?(block)
            if block_pool.key?(block) && block_pool[block] != pool
              fail_input("#{path}:#{line_number}: block #{block} appears in multiple pools")
            end
            block_pool[block] = pool
            phase = record['phase']
            fail_input("#{path}:#{line_number}: phase must be a string") unless phase.is_a?(String)
            route_contexts[route] = {
              block: block, pool: pool, cycle: cycle,
              request: record['request'].to_s, phase: phase
            }
          when 'route_hit', 'route_miss'
            route = nonnegative_integer(record['route'], 'route', "#{path}:#{line_number}")
            context = route_contexts[route]
            fail_input("#{path}:#{line_number}: #{record['kind']} lacks route_begin") unless context
            block = nonnegative_integer(record['block'], 'block', "#{path}:#{line_number}")
            pool = nonnegative_integer(record['pool'], 'pool', "#{path}:#{line_number}")
            fail_input("#{path}:#{line_number}: route block/pool differs from route_begin") unless
              [block, pool] == [context[:block], context[:pool]]
            expert = nonnegative_integer(record['expert'], 'expert', "#{path}:#{line_number}")
            route_experts[route] << expert
          when 'route_end'
            route = nonnegative_integer(record['route'], 'route', "#{path}:#{line_number}")
            context = route_contexts.delete(route)
            fail_input("#{path}:#{line_number}: route_end lacks route_begin") unless context
            %w[block pool cycle].each do |field|
              next unless record.key?(field)
              actual = nonnegative_integer(record[field], field, "#{path}:#{line_number}")
              expected = context[field.to_sym]
              fail_input("#{path}:#{line_number}: route_end #{field} differs from route_begin") unless actual == expected
            end
            experts = route_experts.delete(route).to_a.sort
            next unless context[:request] == request.to_s && context[:phase] == 'decode'
            fail_input("#{path}:#{line_number}: selected route has no expert events") if experts.empty?
            key = [context[:block], context[:pool], context[:cycle]]
            cycle = cycle_sets[key]
            if cycle
              cycle[:experts].merge(experts)
            else
              cycle_sets[key] = { order: line_number, experts: experts.to_set }
            end
          else
            # Other ExpertStore events are counted for the footer but do not
            # affect route demand or the group-cache LRU.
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
    fail_input("#{path}: trace is marked truncated") unless footer['truncated'] == false
    fail_input("#{path}: end event count is missing or incorrect") unless footer['events'] == event_count
    fail_input("#{path}: unclosed route_begin records") unless route_contexts.empty?
    fail_input("#{path}: no matching request=#{request} decode route sets") if cycle_sets.empty?

    cycle_sets.map do |(block, pool, cycle), value|
      { block: block, pool: pool, cycle: cycle,
        order: value[:order], experts: value[:experts].to_a.sort }
    end.sort_by { |route_set| [route_set[:order], route_set[:block], route_set[:pool]] }
  rescue Zlib::GzipFile::Error, Zlib::Error => error
    fail_input("#{path}: invalid gzip stream: #{error.message}")
  end

  class GroupLRU
    attr_reader :hits, :misses, :evictions, :bypasses, :peak_slots, :resident_slots

    def initialize(capacity_slots)
      @capacity_slots = capacity_slots
      @entries = {}
      @resident_slots = 0
      @peak_slots = 0
      @hits = 0
      @misses = 0
      @evictions = 0
      @bypasses = 0
    end

    # Returns :hit, :miss, or :bypass and the keys evicted by this access.
    def access(key, slots)
      if @entries.key?(key)
        weight = @entries.delete(key)
        @entries[key] = weight
        @hits += 1
        return [:hit, []]
      end

      @misses += 1
      if slots > @capacity_slots
        @bypasses += 1
        return [:bypass, []]
      end

      evicted = []
      while @resident_slots + slots > @capacity_slots
        victim, weight = @entries.shift
        raise 'LRU accounting underflow' unless victim
        @resident_slots -= weight
        @evictions += 1
        evicted << victim
      end
      @entries[key] = slots
      @resident_slots += slots
      @peak_slots = [@peak_slots, @resident_slots].max
      [:miss, evicted]
    end
  end

  def replay(route_sets, group_map, capacity_slots:)
    capacity_slots = positive_integer(capacity_slots, 'capacity expert slots')
    cache = GroupLRU.new(capacity_slots)
    group_stats = {}
    total_useful_instances = 0
    total_source_bytes = 0
    miss_useful_bytes = 0
    pair_member_instances = 0
    pair_both_member_events = 0
    pair_demand_events = 0
    pair_both_any_events = 0

    route_sets.each do |route_set|
      partition_key = [route_set[:block], route_set[:pool]]
      partition = group_map[:partitions][partition_key]
      fail_input("trace uses block/pool #{partition_key.inspect} missing from group map") unless partition
      active_groups = {}
      route_set[:experts].each do |expert|
        group = partition[:expert_to_group][expert]
        fail_input("group map lacks expert #{expert} in block/pool #{partition_key.inspect}") unless group
        active = active_groups[group[:key]] ||= { group: group, experts: Set.new }
        active[:experts] << expert
      end

      active_groups.sort_by { |_key, active| active[:group][:members] }.each do |key, active|
        group = active[:group]
        requested_members = active[:experts].to_a.sort
        requested_count = requested_members.length
        bytes = group[:members].length * group_map[:expert_bytes]
        useful_bytes = requested_count * group_map[:expert_bytes]
        cache_state, _evicted_keys = cache.access(key, group[:members].length)
        stats = group_stats[key] ||= {
          block: group[:block], pool: group[:pool], experts: group[:members],
          kind: group[:kind], demand_events: 0, member_expert_instances: 0,
          both_member_events: 0, cache_hits: 0, cache_misses: 0,
          cache_bypasses: 0, source_bytes: 0, useful_bytes: 0,
          miss_useful_bytes: 0
        }
        stats[:demand_events] += 1
        stats[:member_expert_instances] += requested_count
        stats[:useful_bytes] += useful_bytes
        total_useful_instances += requested_count

        if group[:kind] == 'pair'
          pair_demand_events += 1
          if requested_count == 2
            stats[:both_member_events] += 1
            pair_both_any_events += 1
            pair_both_member_events += 2
          end
          pair_member_instances += requested_count
        end

        case cache_state
        when :hit
          stats[:cache_hits] += 1
        when :miss
          stats[:cache_misses] += 1
          stats[:source_bytes] += bytes
          stats[:miss_useful_bytes] += useful_bytes
          total_source_bytes += bytes
          miss_useful_bytes += useful_bytes
        when :bypass
          stats[:cache_misses] += 1
          stats[:cache_bypasses] += 1
          stats[:source_bytes] += bytes
          stats[:miss_useful_bytes] += useful_bytes
          total_source_bytes += bytes
          miss_useful_bytes += useful_bytes
        end
      end
    end

    groups = group_stats.values.sort_by do |stats|
      [stats[:block], stats[:pool], stats[:experts]]
    end.map do |stats|
      pair = stats[:kind] == 'pair'
      {
        **stats,
        partner_use_fraction: pair && stats[:member_expert_instances].positive? ?
          (2.0 * stats[:both_member_events] / stats[:member_expert_instances]) : nil,
        both_given_any_demand_fraction: pair && stats[:demand_events].positive? ?
          (stats[:both_member_events].to_f / stats[:demand_events]) : nil,
        cache_hit_rate: rate(stats[:cache_hits], stats[:cache_hits] + stats[:cache_misses]),
        miss_read_amplification: ratio(stats[:source_bytes], stats[:miss_useful_bytes]),
        end_to_end_amplification: ratio(stats[:source_bytes], stats[:useful_bytes])
      }
    end

    total_cache_references = cache.hits + cache.misses
    {
      schema: 'iq3-group-replay-v1',
      status: 'offline_group_lru_source_byte_estimate',
      group_map_schema: group_map[:schema],
      expert_bytes_proxy: group_map[:expert_bytes],
      no_padding: true,
      capacity_expert_slots: capacity_slots,
      route_sets: route_sets.length,
      useful_expert_instances: total_useful_instances,
      useful_expert_bytes: total_useful_instances * group_map[:expert_bytes],
      physical_source_bytes: total_source_bytes,
      amplification: ratio(total_source_bytes, total_useful_instances * group_map[:expert_bytes]),
      group_cache: {
        references: total_cache_references,
        hits: cache.hits,
        misses: cache.misses,
        hit_rate: rate(cache.hits, total_cache_references),
        evictions: cache.evictions,
        noncacheable_group_bypasses: cache.bypasses,
        peak_resident_expert_slots: cache.peak_slots,
        final_resident_expert_slots: cache.resident_slots
      },
      on_group_misses: {
        useful_expert_bytes: miss_useful_bytes,
        physical_source_bytes: total_source_bytes,
        read_amplification: ratio(total_source_bytes, miss_useful_bytes)
      },
      pair_partner_use: {
        pair_group_demand_events: pair_demand_events,
        events_using_both_members: pair_both_any_events,
        both_given_any_demand_fraction: rate(pair_both_any_events, pair_demand_events),
        member_expert_instances: pair_member_instances,
        member_instances_with_partner: pair_both_member_events,
        partner_use_fraction: rate(pair_both_member_events, pair_member_instances)
      },
      groups: groups,
      limitations: 'Uses one global LRU and does not model per-block L1 reservations. No speculative reads, retries, device bandwidth/latency, filesystem caching, or concurrent GPU effects are modeled. Source bytes are the full unpadded group payload on each LRU miss; hits read zero source bytes.'
    }
  end

  def rate(numerator, denominator)
    denominator.zero? ? 0.0 : numerator.to_f / denominator
  end

  def ratio(numerator, denominator)
    denominator.zero? ? 0.0 : numerator.to_f / denominator
  end

  def cli(argv)
    options = { request: '1', capacity_slots: nil }
    parser = OptionParser.new do |opts|
      opts.banner = 'Usage: ruby iq3_group_replay.rb TRACE.jsonl[.gz] GROUP_REPORT.json --capacity-expert-slots N [options]'
      opts.on('--capacity-expert-slots N', Integer, 'Global LRU capacity measured in expert-payload slots') do |value|
        options[:capacity_slots] = value
      end
      opts.on('--request ID', 'Request ID to replay (default: 1)') { |value| options[:request] = value }
      opts.on('-h', '--help', 'Show this help') do
        puts opts
        return 0
      end
    end
    parser.parse!(argv)
    trace_path = argv.shift
    group_map_path = argv.shift
    fail_input(parser.to_s) unless trace_path && group_map_path && argv.empty?
    fail_input('--capacity-expert-slots is required') unless options[:capacity_slots]

    group_map = load_group_map(group_map_path)
    route_sets = load_route_sets(trace_path, request: options[:request])
    puts JSON.pretty_generate(replay(route_sets, group_map,
                                     capacity_slots: options[:capacity_slots]))
    0
  rescue ArgumentError, OptionParser::ParseError, Errno::ENOENT, Zlib::Error => error
    warn "iq3_group_replay: #{error.message}"
    2
  end
end

exit(IQ3GroupReplay.cli(ARGV)) if $PROGRAM_NAME == __FILE__
