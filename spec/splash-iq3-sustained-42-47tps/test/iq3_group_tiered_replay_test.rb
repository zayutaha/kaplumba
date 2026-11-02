# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'tmpdir'
require 'zlib'

require_relative '../tools/iq3_group_tiered_replay'

class IQ3GroupTieredReplayTest < Minitest::Test
  def test_l1_hit_charges_source_bytes_once_and_makes_no_payload_copies
    result = replay_case(
      partitions: [partition(0, 0, [[1, 2]])],
      routes: [route(1, 0, 0, [1, 2]), route(2, 0, 0, [1, 2])],
      l1: 2, l2: 2
    )

    assert_equal 1, result[:source_misses]
    assert_equal 1, result.dig(:l1_l2_cache, :l1_hits)
    assert_equal 0, result.dig(:l1_l2_cache, :l2_hits)
    assert_equal 200, result[:physical_source_bytes]
    assert_equal 400, result[:useful_expert_bytes]
    assert_in_delta 0.5, result[:amplification], 1e-12
    assert_equal 0, result[:payload_copies]
    assert_equal 2, result.dig(:l1_l2_cache, :peak_l1_resident_slots)
    assert_equal 0, result.dig(:l1_l2_cache, :peak_l2_resident_slots)
  end

  def test_l2_hit_promotes_metadata_and_demotes_l1_victim_without_copy
    result = replay_case(
      partitions: [partition(0, 0, [[1, 2], [3, 4]])],
      routes: [route(1, 0, 0, [1, 2]), route(2, 0, 0, [3, 4]), route(3, 0, 0, [1, 2])],
      l1: 2, l2: 2
    )

    cache = result[:l1_l2_cache]
    assert_equal 2, result[:source_misses]
    assert_equal 1, cache[:l2_hits]
    assert_equal 1, cache[:promotions]
    assert_equal 2, cache[:l1_to_l2_demotions]
    assert_equal 0, cache[:l2_evictions]
    assert_equal 400, result[:physical_source_bytes]
    assert_equal 0, result[:payload_copies]
    assert_operator cache[:final_l1_resident_slots], :<=, 2
    assert_operator cache[:final_l2_resident_slots], :<=, 2
  end

  def test_global_l2_lru_evicts_oldest_demoted_group_across_blocks
    result = replay_case(
      partitions: [partition(0, 0, [[1, 2], [3, 4]]),
                   partition(1, 1, [[5, 6], [7, 8]])],
      routes: [route(1, 0, 0, [1, 2]), route(2, 0, 0, [3, 4]),
               route(3, 1, 1, [5, 6]), route(4, 1, 1, [7, 8]),
               route(5, 0, 0, [1, 2])],
      l1: 2, l2: 2
    )

    cache = result[:l1_l2_cache]
    assert_equal 5, result[:source_misses]
    assert_equal 2, cache[:l2_evictions]
    assert_equal 0, cache[:l2_hits]
    assert_equal 1000, result[:physical_source_bytes]
    assert_operator cache[:peak_l2_resident_slots], :<=, 2
    assert_operator cache[:peak_total_resident_slots], :<=, 6
  end

  def test_same_expert_ids_in_different_block_pool_partitions_are_not_shared
    result = replay_case(
      partitions: [partition(0, 0, [[1, 2]]), partition(1, 1, [[1, 2]])],
      routes: [route(1, 0, 0, [1, 2]), route(2, 1, 1, [1, 2])],
      l1: 0, l2: 2
    )

    cache = result[:l1_l2_cache]
    assert_equal 2, result[:source_misses]
    assert_equal 0, cache[:l2_hits]
    assert_equal 1, cache[:l2_evictions]
    assert_equal 400, result[:physical_source_bytes]
    assert_equal [0, 1], result[:observed_blocks]
  end

  def test_pair_read_uses_full_unpadded_group_bytes_when_only_one_member_is_used
    result = replay_case(
      partitions: [partition(0, 0, [[1, 2]])],
      routes: [route(1, 0, 0, [1])],
      l1: 2, l2: 0
    )

    assert_equal 200, result[:physical_source_bytes]
    assert_equal 100, result[:useful_expert_bytes]
    assert_in_delta 2.0, result[:amplification], 1e-12
    assert_equal true, result[:no_padding]
    assert_equal 0, result[:payload_copies]
    assert_equal 0, result.dig(:pair_partner_use, :member_instances_with_partner)
  end

  def test_groups_larger_than_l1_are_kept_in_global_l2_and_hit_there
    result = replay_case(
      partitions: [partition(0, 0, [[1, 2]])],
      routes: [route(1, 0, 0, [1]), route(2, 0, 0, [2])],
      l1: 1, l2: 2
    )

    cache = result[:l1_l2_cache]
    assert_equal 1, result[:source_misses]
    assert_equal 1, cache[:l2_hits]
    assert_equal 0, cache[:promotions]
    assert_equal 200, result[:physical_source_bytes]
    assert_equal 0, cache[:peak_l1_resident_slots]
    assert_equal 2, cache[:peak_l2_resident_slots]
  end

  def test_oversized_groups_bypass_without_exceeding_either_budget
    result = replay_case(
      partitions: [partition(0, 0, [[1, 2]])],
      routes: [route(1, 0, 0, [1, 2]), route(2, 0, 0, [1, 2])],
      l1: 1, l2: 1
    )

    cache = result[:l1_l2_cache]
    assert_equal 2, result[:source_misses]
    assert_equal 2, cache[:source_bypasses]
    assert_equal 400, result[:physical_source_bytes]
    assert_equal 0, cache[:peak_l1_resident_slots]
    assert_equal 0, cache[:peak_l2_resident_slots]
    assert_operator cache[:peak_l1_resident_slots], :<=, cache[:l1_reserved_slots_total]
    assert_operator cache[:peak_l2_resident_slots], :<=, cache[:l2_capacity_expert_slots]
    assert_operator cache[:peak_total_resident_slots], :<=, cache[:total_logical_slot_capacity]
  end

  def test_cache_budgets_are_reserved_per_block_and_shared_for_l2
    result = replay_case(
      partitions: [partition(0, 0, [[1, 2], [3, 4]]),
                   partition(1, 1, [[5, 6], [7, 8]])],
      routes: [route(1, 0, 0, [1, 2]), route(2, 0, 0, [3, 4]),
               route(3, 1, 1, [5, 6]), route(4, 1, 1, [7, 8])],
      l1: 2, l2: 2
    )

    cache = result[:l1_l2_cache]
    assert_equal 4, cache[:l1_reserved_slots_total]
    assert_equal({ 0 => 2, 1 => 2 }, cache[:peak_l1_slots_by_block])
    assert_operator cache[:peak_l1_resident_slots], :<=, 4
    assert_operator cache[:peak_l2_resident_slots], :<=, 2
    assert_operator cache[:peak_total_resident_slots], :<=, 6
  end

  def test_cli_emits_json_with_l1_l2_and_full_source_byte_counters
    with_inputs([partition(0, 0, [[1, 2]])], [route(1, 0, 0, [1])]) do |trace_path, map_path|
      script = File.expand_path('../tools/iq3_group_tiered_replay.rb', __dir__)
      stdout, stderr, status = Open3.capture3(
        RbConfig.ruby, script, trace_path, map_path,
        '--l1-slots-per-block', '2', '--l2-expert-slots', '0'
      )

      assert status.success?, stderr
      result = JSON.parse(stdout)
      assert_equal 'iq3-group-tiered-replay-v1', result['schema']
      assert_equal 200, result['physical_source_bytes']
      assert_equal 100, result['useful_expert_bytes']
      assert_equal 0, result['payload_copies']
      assert_includes result['limitations'], 'speculation'
    end
  end

  def test_truncated_trace_and_missing_group_partition_fail_closed
    with_inputs([partition(0, 0, [[1, 2]])], [route(1, 0, 0, [1])], truncated: true) do |trace_path, map_path|
      assert_raises_with('trace is marked truncated') do
        load_and_replay(trace_path, map_path, l1: 2, l2: 0)
      end
    end

    with_inputs([partition(0, 1, [[1, 2]])], [route(1, 0, 0, [1])]) do |trace_path, map_path|
      assert_raises_with('missing from group map') do
        load_and_replay(trace_path, map_path, l1: 2, l2: 0)
      end
    end
  end

  private

  def replay_case(partitions:, routes:, l1:, l2:)
    with_inputs(partitions, routes) do |trace_path, map_path|
      load_and_replay(trace_path, map_path, l1: l1, l2: l2)
    end
  end

  def load_and_replay(trace_path, map_path, l1:, l2:)
    route_sets = IQ3GroupReplay.load_route_sets(trace_path)
    group_map = IQ3GroupReplay.load_group_map(map_path)
    IQ3GroupTieredReplay.replay(route_sets, group_map,
                                l1_slots_per_block: l1, l2_slots: l2)
  end

  def assert_raises_with(message)
    error = assert_raises(ArgumentError) { yield }
    assert_includes error.message, message
  end

  def with_inputs(partitions, routes, truncated: false)
    Dir.mktmpdir('iq3-group-tiered') do |directory|
      trace_path = File.join(directory, 'trace.jsonl.gz')
      map_path = File.join(directory, 'groups.json')
      File.write(map_path, JSON.pretty_generate(
        'schema' => 'iq3-group-cluster-v1',
        'expert_bytes_proxy' => 100,
        'partitions' => partitions
      ))
      events = []
      pool_blocks = Hash.new { |hash, key| hash[key] = [] }
      partitions.each { |item| pool_blocks[item['pool']] << item['block'] }
      routes.each { |item| pool_blocks[item[:pool]] << item[:block] }
      pool_blocks.each do |pool, pool_block_list|
        blocks = pool_block_list.uniq
        events << event('pool_init', pool: pool, blocks: blocks)
      end
      routes.each do |item|
        events.concat(route_events(item))
      end
      write_trace(trace_path, events, truncated: truncated)
      yield trace_path, map_path
    end
  end

  def partition(block, pool, pairs, singles = [])
    {
      'block' => block,
      'pool' => pool,
      'pairs' => pairs.map { |a, b| { 'expert_a' => a, 'expert_b' => b } },
      'unpaired_experts' => singles
    }
  end

  def route(id, block, pool, experts)
    { id: id, block: block, pool: pool, experts: experts }
  end

  def route_events(item)
    [
      event('route_begin', route: item[:id], block: item[:block], pool: item[:pool],
                           cycle: item[:id], request: 1, phase: 'decode'),
      *item[:experts].map do |expert|
        event('route_miss', route: item[:id], block: item[:block],
                            pool: item[:pool], expert: expert)
      end,
      event('route_end', route: item[:id], block: item[:block], pool: item[:pool],
                         cycle: item[:id])
    ]
  end

  def event(kind, fields = {})
    { 'type' => 'event', 'sequence' => 0, 'kind' => kind }.merge(fields.transform_keys(&:to_s))
  end

  def write_trace(path, events, truncated: false)
    Zlib::GzipWriter.open(path) do |writer|
      writer.puts(JSON.generate('type' => 'begin', 'schema' => 'expert-store-trace-v1'))
      events.each { |record| writer.puts(JSON.generate(record)) }
      writer.puts(JSON.generate('type' => 'end', 'events' => events.length,
                                'truncated' => truncated))
    end
  end
end
