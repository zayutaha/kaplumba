# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'tmpdir'
require 'zlib'

require_relative '../tools/iq3_group_replay'

class IQ3GroupReplayTest < Minitest::Test
  def test_exact_lru_hits_and_misses_charge_full_pair_once
    with_files do |trace_path, map_path|
      write_map(map_path, [partition(0, 0, [[1, 2]])])
      write_trace(trace_path, [
        pool_init(0, [0]),
        *route(1, block: 0, pool: 0, cycle: 1, request: 1, phase: 'decode', experts: [1, 2]),
        *route(2, block: 0, pool: 0, cycle: 2, request: 1, phase: 'decode', experts: [1, 2])
      ])

      result = run_replay(trace_path, map_path, capacity: 2)
      assert_equal 1, result.dig(:group_cache, :hits)
      assert_equal 1, result.dig(:group_cache, :misses)
      assert_equal 0, result.dig(:group_cache, :evictions)
      assert_equal 200, result[:physical_source_bytes]
      assert_equal 400, result[:useful_expert_bytes]
      assert_in_delta 0.5, result[:amplification], 1e-12
      assert_equal true, result[:no_padding]
      assert_in_delta 1.0, result.dig(:pair_partner_use, :partner_use_fraction), 1e-12
    end
  end

  def test_one_of_two_pair_members_causes_two_x_cold_read_amplification
    with_files do |trace_path, map_path|
      write_map(map_path, [partition(0, 0, [[1, 2]])])
      write_trace(trace_path, [
        pool_init(0, [0]),
        *route(1, block: 0, pool: 0, cycle: 1, request: 1, phase: 'decode', experts: [1])
      ])

      result = run_replay(trace_path, map_path, capacity: 2)
      assert_equal 200, result[:physical_source_bytes]
      assert_equal 100, result[:useful_expert_bytes]
      assert_in_delta 2.0, result[:amplification], 1e-12
      assert_in_delta 2.0, result.dig(:on_group_misses, :read_amplification), 1e-12
      assert_in_delta 0.0, result.dig(:pair_partner_use, :partner_use_fraction), 1e-12
    end
  end

  def test_lru_touch_changes_victim_and_counts_evictions
    with_files do |trace_path, map_path|
      write_map(map_path, [partition(0, 0, [[1, 2], [3, 4], [5, 6]])])
      write_trace(trace_path, [
        pool_init(0, [0]),
        *route(1, block: 0, pool: 0, cycle: 1, request: 1, phase: 'decode', experts: [1, 2]),
        *route(2, block: 0, pool: 0, cycle: 2, request: 1, phase: 'decode', experts: [3, 4]),
        *route(3, block: 0, pool: 0, cycle: 3, request: 1, phase: 'decode', experts: [1, 2]),
        *route(4, block: 0, pool: 0, cycle: 4, request: 1, phase: 'decode', experts: [5, 6]),
        *route(5, block: 0, pool: 0, cycle: 5, request: 1, phase: 'decode', experts: [3, 4])
      ])

      result = run_replay(trace_path, map_path, capacity: 4)
      assert_equal 1, result.dig(:group_cache, :hits)
      assert_equal 4, result.dig(:group_cache, :misses)
      assert_equal 2, result.dig(:group_cache, :evictions)
      assert_equal 800, result[:physical_source_bytes]
      assert_equal 1000, result[:useful_expert_bytes]
      assert_in_delta 0.8, result[:amplification], 1e-12
    end
  end

  def test_cache_keys_are_scoped_to_block_and_pool
    with_files do |trace_path, map_path|
      write_map(map_path, [partition(0, 0, [[1, 2]]), partition(1, 1, [[1, 2]])])
      write_trace(trace_path, [
        pool_init(0, [0]), pool_init(1, [1]),
        *route(1, block: 0, pool: 0, cycle: 1, request: 1, phase: 'decode', experts: [1, 2]),
        *route(2, block: 1, pool: 1, cycle: 1, request: 1, phase: 'decode', experts: [1, 2])
      ])

      result = run_replay(trace_path, map_path, capacity: 2)
      assert_equal 0, result.dig(:group_cache, :hits)
      assert_equal 2, result.dig(:group_cache, :misses)
      assert_equal 1, result.dig(:group_cache, :evictions)
      assert_equal 400, result[:physical_source_bytes]
    end
  end

  def test_trace_rejects_a_block_assigned_to_multiple_pools
    with_files do |trace_path, _map_path|
      write_trace(trace_path, [
        pool_init(0, [0]), pool_init(1, [0]),
        *route(1, block: 0, pool: 0, cycle: 1, request: 1, phase: 'decode', experts: [1]),
        *route(2, block: 0, pool: 1, cycle: 2, request: 1, phase: 'decode', experts: [2])
      ])

      assert_raises_with('block 0 appears in multiple pools') do
        IQ3GroupReplay.load_route_sets(trace_path)
      end
    end
  end

  def test_pair_larger_than_capacity_is_read_but_not_cached
    with_files do |trace_path, map_path|
      write_map(map_path, [partition(0, 0, [[1, 2]])])
      write_trace(trace_path, [
        pool_init(0, [0]),
        *route(1, block: 0, pool: 0, cycle: 1, request: 1, phase: 'decode', experts: [1, 2]),
        *route(2, block: 0, pool: 0, cycle: 2, request: 1, phase: 'decode', experts: [1, 2])
      ])

      result = run_replay(trace_path, map_path, capacity: 1)
      assert_equal 0, result.dig(:group_cache, :hits)
      assert_equal 2, result.dig(:group_cache, :misses)
      assert_equal 2, result.dig(:group_cache, :noncacheable_group_bypasses)
      assert_equal 0, result.dig(:group_cache, :evictions)
      assert_equal 400, result[:physical_source_bytes]
      assert_equal 0, result.dig(:group_cache, :final_resident_expert_slots)
      assert_equal 2, result[:groups].first[:cache_misses]
    end
  end

  def test_trace_rejects_truncation_bad_footer_and_open_routes
    with_files do |trace_path, map_path|
      write_map(map_path, [partition(0, 0, [[1, 2]])])
      events = [pool_init(0, [0]), *route(1, block: 0, pool: 0, cycle: 1,
        request: 1, phase: 'decode', experts: [1, 2])]

      write_trace(trace_path, events, truncated: true)
      assert_raises_with('trace is marked truncated') do
        IQ3GroupReplay.load_route_sets(trace_path)
      end

      write_trace(trace_path, events, footer_events: 1)
      assert_raises_with('event count is missing or incorrect') do
        IQ3GroupReplay.load_route_sets(trace_path)
      end

      write_trace(trace_path, events.reject { |event| event['kind'] == 'route_end' })
      assert_raises_with('unclosed route_begin records') do
        IQ3GroupReplay.load_route_sets(trace_path)
      end
    end
  end

  def test_trace_and_group_map_reject_malformed_or_inconsistent_records
    with_files do |trace_path, map_path|
      write_map(map_path, [partition(0, 0, [[1, 2]])])
      write_trace(trace_path, [pool_init(0, [0]),
        *route(1, block: 0, pool: 0, cycle: 1, request: 1, phase: 'decode', experts: [1, 3])])
      route_sets = IQ3GroupReplay.load_route_sets(trace_path)
      group_map = IQ3GroupReplay.load_group_map(map_path)
      assert_raises_with('group map lacks expert 3') do
        IQ3GroupReplay.replay(route_sets, group_map, capacity_slots: 2)
      end

      write_map(map_path, [partition(0, 0, [[1, 2], [2, 3]])])
      assert_raises_with('expert 2 appears in more than one group') do
        IQ3GroupReplay.load_group_map(map_path)
      end

      write_map(map_path, [partition(0, 1, [[1, 2]])])
      valid_map = IQ3GroupReplay.load_group_map(map_path)
      assert_raises_with('block/pool [0, 0] missing from group map') do
        IQ3GroupReplay.replay(route_sets, valid_map, capacity_slots: 2)
      end

      Zlib::GzipWriter.open(trace_path) { |writer| writer.write("{bad json}\n") }
      assert_raises_with('invalid JSON') do
        IQ3GroupReplay.load_route_sets(trace_path)
      end
    end
  end

  def test_cli_emits_json_with_byte_and_cache_counters
    with_files do |trace_path, map_path|
      write_map(map_path, [partition(0, 0, [[1, 2]])])
      write_trace(trace_path, [pool_init(0, [0]),
        *route(1, block: 0, pool: 0, cycle: 1, request: 1, phase: 'decode', experts: [1])])
      script = File.expand_path('../tools/iq3_group_replay.rb', __dir__)
      stdout, stderr, status = Open3.capture3(
        RbConfig.ruby, script, trace_path, map_path, '--capacity-expert-slots', '2'
      )

      assert status.success?, stderr
      result = JSON.parse(stdout)
      assert_equal 'iq3-group-replay-v1', result['schema']
      assert_equal 100, result['useful_expert_bytes']
      assert_equal 200, result['physical_source_bytes']
      assert_in_delta 2.0, result['amplification'], 1e-12
      assert_equal true, result['no_padding']
      assert_includes result['limitations'], 'No speculative reads'
    end
  end

  private

  def assert_raises_with(message)
    error = assert_raises(ArgumentError) { yield }
    assert_includes error.message, message
  end

  def with_files
    Dir.mktmpdir('iq3-group-replay') do |directory|
      yield File.join(directory, 'trace.jsonl.gz'), File.join(directory, 'groups.json')
    end
  end

  def pool_init(pool, blocks)
    event('pool_init', pool: pool, blocks: blocks)
  end

  def event(kind, fields = {})
    { 'type' => 'event', 'sequence' => 0, 'kind' => kind }.merge(fields.transform_keys(&:to_s))
  end

  def route(id, block:, pool:, cycle:, request:, phase:, experts:)
    [
      event('route_begin', route: id, block: block, pool: pool, cycle: cycle,
                          request: request, phase: phase),
      *experts.map do |expert|
        event('route_miss', route: id, block: block, pool: pool, expert: expert)
      end,
      event('route_end', route: id, block: block, pool: pool, cycle: cycle)
    ]
  end

  def partition(block, pool, pairs, singles = [])
    {
      'block' => block,
      'pool' => pool,
      'pairs' => pairs.map { |a, b| { 'expert_a' => a, 'expert_b' => b } },
      'unpaired_experts' => singles
    }
  end

  def write_map(path, partitions, expert_bytes: 100)
    File.write(path, JSON.pretty_generate(
      'schema' => 'iq3-group-cluster-v1',
      'status' => 'exploratory_uncached_source_read_estimate',
      'request' => '1',
      'expert_bytes_proxy' => expert_bytes,
      'partitions' => partitions
    ))
  end

  def write_trace(path, events, truncated: false, footer_events: nil, gzip: true)
    records = [
      { 'type' => 'begin', 'version' => 1, 'limit_bytes' => 1_048_576 },
      *events,
      { 'type' => 'end', 'events' => footer_events || events.length, 'truncated' => truncated }
    ]
    body = records.map { |record| JSON.generate(record) + "\n" }.join
    if gzip
      Zlib::GzipWriter.open(path) { |writer| writer.write(body) }
    else
      File.write(path, body)
    end
  end

  def run_replay(trace_path, map_path, capacity:)
    route_sets = IQ3GroupReplay.load_route_sets(trace_path)
    group_map = IQ3GroupReplay.load_group_map(map_path)
    IQ3GroupReplay.replay(route_sets, group_map, capacity_slots: capacity)
  end
end
