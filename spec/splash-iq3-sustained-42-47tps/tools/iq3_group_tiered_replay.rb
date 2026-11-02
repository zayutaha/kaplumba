#!/usr/bin/env ruby
# frozen_string_literal: true

# L1-aware replay for iq3-group-cluster-v1 group maps. Per-block L1 and global
# L2 are policy tiers over unique logical group slots: promotion/demotion moves
# ownership metadata only, with zero payload copies. Source bytes are charged
# only when a requested group is absent from both tiers.

require 'json'
require 'optparse'
require 'set'

require_relative 'iq3_group_replay'

module IQ3GroupTieredReplay
  module_function

  def fail_input(message)
    IQ3GroupReplay.fail_input(message)
  end

  def nonnegative_integer(value, name)
    fail_input("#{name} must be a non-negative integer") unless value.is_a?(Integer) && value >= 0
    value
  end

  class TieredCache
    attr_reader :l1_hits, :l2_hits, :source_misses, :source_bypasses,
                :l1_evictions, :l1_demotions, :l1_discards, :l2_evictions,
                :l2_insertions, :promotions, :payload_copies,
                :peak_l1_slots, :peak_l2_slots, :peak_total_slots,
                :final_l1_slots, :final_l2_slots, :peak_l1_by_block

    def initialize(l1_slots_per_block:, l2_slots:, blocks:)
      @l1_capacity = l1_slots_per_block
      @l2_capacity = l2_slots
      @blocks = blocks.sort
      @l1 = Hash.new { |hash, block| hash[block] = {} }
      @l1_used = Hash.new(0)
      @l2 = {}
      @l2_used = 0
      @l1_hits = 0
      @l2_hits = 0
      @source_misses = 0
      @source_bypasses = 0
      @l1_evictions = 0
      @l1_demotions = 0
      @l1_discards = 0
      @l2_evictions = 0
      @l2_insertions = 0
      @promotions = 0
      @payload_copies = 0
      @peak_l1_slots = 0
      @peak_l2_slots = 0
      @peak_total_slots = 0
      @peak_l1_by_block = Hash.new(0)
    end

    # Outcomes: :l1_hit, :l2_promotion, :l2_hit_unpromoted,
    # :source_miss_l1, :source_miss_l2, :source_bypass.
    def access(group)
      key = group[:key]
      block = group[:block]
      slots = group[:members].length
      l1 = @l1[block]

      if l1.key?(key)
        weight = l1.delete(key)
        l1[key] = weight
        @l1_hits += 1
        return :l1_hit
      end

      if @l2.key?(key)
        if slots <= @l1_capacity
          weight = @l2.delete(key)
          @l2_used -= weight
          @l2_hits += 1
          @promotions += 1
          make_l1_room(block, slots)
          insert_l1(block, key, weight)
          return :l2_promotion
        end

        weight = @l2.delete(key)
        @l2[key] = weight
        @l2_hits += 1
        return :l2_hit_unpromoted
      end

      @source_misses += 1
      if slots <= @l1_capacity
        make_l1_room(block, slots)
        insert_l1(block, key, slots)
        :source_miss_l1
      elsif insert_l2(key, slots)
        :source_miss_l2
      else
        @source_bypasses += 1
        :source_bypass
      end
    end

    def snapshot
      @final_l1_slots = @l1_used.values.sum
      @final_l2_slots = @l2_used
      {
        l1_slots_per_block: @l1_capacity,
        l1_reserved_slots_total: @blocks.length * @l1_capacity,
        l2_capacity_expert_slots: @l2_capacity,
        l1_hits: @l1_hits,
        l2_hits: @l2_hits,
        source_misses: @source_misses,
        source_bypasses: @source_bypasses,
        promotions: @promotions,
        l1_evictions: @l1_evictions,
        l1_to_l2_demotions: @l1_demotions,
        l1_discards_when_l2_cannot_fit: @l1_discards,
        l2_insertions: @l2_insertions,
        l2_evictions: @l2_evictions,
        payload_copies: @payload_copies,
        peak_l1_resident_slots: @peak_l1_slots,
        peak_l1_slots_by_block: @peak_l1_by_block.sort.to_h,
        peak_l2_resident_slots: @peak_l2_slots,
        peak_total_resident_slots: @peak_total_slots,
        final_l1_resident_slots: @final_l1_slots,
        final_l2_resident_slots: @final_l2_slots,
        total_logical_slot_capacity: @blocks.length * @l1_capacity + @l2_capacity
      }
    end

    private

    def make_l1_room(block, required_slots)
      while @l1_used[block] + required_slots > @l1_capacity
        key, weight = @l1[block].shift
        raise 'L1 accounting underflow' unless key
        @l1_used[block] -= weight
        @l1_evictions += 1
        if insert_l2(key, weight)
          @l1_demotions += 1
        else
          @l1_discards += 1
        end
      end
    end

    def insert_l1(block, key, weight)
      @l1[block][key] = weight
      @l1_used[block] += weight
      update_peaks
    end

    def insert_l2(key, weight)
      return false if weight > @l2_capacity

      while @l2_used + weight > @l2_capacity
        victim, victim_weight = @l2.shift
        raise 'L2 accounting underflow' unless victim
        @l2_used -= victim_weight
        @l2_evictions += 1
      end
      @l2[key] = weight
      @l2_used += weight
      @l2_insertions += 1
      update_peaks
      true
    end

    def update_peaks
      l1_total = @l1_used.values.sum
      @peak_l1_slots = [@peak_l1_slots, l1_total].max
      @l1_used.each do |block, used|
        @peak_l1_by_block[block] = [@peak_l1_by_block[block], used].max
      end
      @peak_l2_slots = [@peak_l2_slots, @l2_used].max
      @peak_total_slots = [@peak_total_slots, l1_total + @l2_used].max
    end
  end

  def ratio(numerator, denominator)
    denominator.zero? ? 0.0 : numerator.to_f / denominator
  end

  def replay(route_sets, group_map, l1_slots_per_block:, l2_slots:)
    l1_slots_per_block = nonnegative_integer(l1_slots_per_block, 'L1 slots per block')
    l2_slots = nonnegative_integer(l2_slots, 'L2 expert slots')
    blocks = route_sets.map { |route_set| route_set[:block] }.uniq
    fail_input('no route blocks to replay') if blocks.empty?
    cache = TieredCache.new(l1_slots_per_block: l1_slots_per_block,
                            l2_slots: l2_slots, blocks: blocks)
    group_stats = {}
    useful_instances = 0
    useful_miss_instances = 0
    source_bytes = 0
    pair_member_instances = 0
    pair_both_member_instances = 0
    pair_demand_groups = 0
    pair_both_group_events = 0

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
        requested = active[:experts].to_a.sort
        requested_count = requested.length
        useful_bytes = requested_count * group_map[:expert_bytes]
        group_bytes = group[:members].length * group_map[:expert_bytes]
        outcome = cache.access(group)
        stats = group_stats[key] ||= {
          block: group[:block], pool: group[:pool], experts: group[:members], kind: group[:kind],
          demand_events: 0, useful_expert_instances: 0, both_member_events: 0,
          l1_hits: 0, l2_hits: 0, source_misses: 0, source_bytes: 0,
          useful_bytes: 0, useful_bytes_on_source_misses: 0
        }
        stats[:demand_events] += 1
        stats[:useful_expert_instances] += requested_count
        stats[:useful_bytes] += useful_bytes
        useful_instances += requested_count

        if group[:kind] == 'pair'
          pair_demand_groups += 1
          pair_member_instances += requested_count
          if requested_count == 2
            stats[:both_member_events] += 1
            pair_both_group_events += 1
            pair_both_member_instances += 2
          end
        end

        case outcome
        when :l1_hit
          stats[:l1_hits] += 1
        when :l2_promotion, :l2_hit_unpromoted
          stats[:l2_hits] += 1
        when :source_miss_l1, :source_miss_l2, :source_bypass
          stats[:source_misses] += 1
          stats[:source_bytes] += group_bytes
          stats[:useful_bytes_on_source_misses] += useful_bytes
          source_bytes += group_bytes
          useful_miss_instances += requested_count
        else
          raise "unknown tiered-cache outcome: #{outcome.inspect}"
        end
      end
    end

    groups = group_stats.values.sort_by do |stats|
      [stats[:block], stats[:pool], stats[:experts]]
    end.map do |stats|
      pair = stats[:kind] == 'pair'
      {
        **stats,
        partner_use_fraction: pair && stats[:useful_expert_instances].positive? ?
          (2.0 * stats[:both_member_events] / stats[:useful_expert_instances]) : nil,
        both_given_any_demand_fraction: pair && stats[:demand_events].positive? ?
          (stats[:both_member_events].to_f / stats[:demand_events]) : nil,
        end_to_end_amplification: ratio(stats[:source_bytes], stats[:useful_bytes]),
        source_miss_read_amplification: ratio(stats[:source_bytes], stats[:useful_bytes_on_source_misses])
      }
    end
    cache_status = cache.snapshot

    {
      schema: 'iq3-group-tiered-replay-v1',
      status: 'offline_l1_l2_group_source_byte_estimate',
      group_map_schema: group_map[:schema],
      expert_bytes_proxy: group_map[:expert_bytes],
      no_padding: true,
      payload_copies: 0,
      l1_slots_per_block: l1_slots_per_block,
      l2_expert_slots: l2_slots,
      observed_blocks: blocks.sort,
      route_sets: route_sets.length,
      useful_expert_instances: useful_instances,
      useful_expert_bytes: useful_instances * group_map[:expert_bytes],
      physical_source_bytes: source_bytes,
      amplification: ratio(source_bytes, useful_instances * group_map[:expert_bytes]),
      source_misses: cache.source_misses,
      source_bypasses: cache.source_bypasses,
      source_miss_useful_expert_bytes: useful_miss_instances * group_map[:expert_bytes],
      source_miss_amplification: ratio(source_bytes, useful_miss_instances * group_map[:expert_bytes]),
      l1_l2_cache: cache_status,
      pair_partner_use: {
        pair_group_demand_events: pair_demand_groups,
        events_using_both_members: pair_both_group_events,
        both_given_any_demand_fraction: ratio(pair_both_group_events, pair_demand_groups),
        member_expert_instances: pair_member_instances,
        member_instances_with_partner: pair_both_member_instances,
        partner_use_fraction: ratio(pair_both_member_instances, pair_member_instances)
      },
      groups: groups,
      limitations: 'Uses expert_bytes_proxy rather than exact per-layout source extents. Omits SSD/device timing, speculation, retries, filesystem caching and GPU overlap. Groups move between L1 and L2 by metadata only; payload copies are modeled as zero.'
    }
  end

  def cli(argv)
    options = { request: '1', l1_slots: 60, l2_slots: 3584 }
    parser = OptionParser.new do |opts|
      opts.banner = 'Usage: ruby iq3_group_tiered_replay.rb TRACE.jsonl[.gz] GROUP_REPORT.json [options]'
      opts.on('--l1-slots-per-block N', Integer, 'Per-block L1 capacity in expert-payload slots (default: 60)') do |value|
        options[:l1_slots] = value
      end
      opts.on('--l2-expert-slots N', Integer, 'Global L2 capacity in expert-payload slots (default: 3584)') do |value|
        options[:l2_slots] = value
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
    IQ3GroupReplay.fail_input(parser.to_s) unless trace_path && group_map_path && argv.empty?

    group_map = IQ3GroupReplay.load_group_map(group_map_path)
    route_sets = IQ3GroupReplay.load_route_sets(trace_path, request: options[:request])
    puts JSON.pretty_generate(replay(route_sets, group_map,
                                     l1_slots_per_block: options[:l1_slots],
                                     l2_slots: options[:l2_slots]))
    0
  rescue ArgumentError, OptionParser::ParseError, Errno::ENOENT, Zlib::Error => error
    warn "iq3_group_tiered_replay: #{error.message}"
    2
  end
end

exit(IQ3GroupTieredReplay.cli(ARGV)) if $PROGRAM_NAME == __FILE__
