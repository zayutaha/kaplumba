# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'tmpdir'
require 'zlib'

require_relative '../tools/iq3_group_cluster'

class IQ3GroupClusterTest < Minitest::Test
  def repeat_sets(sets, count)
    Array.new(count) { sets }.flatten(1)
  end

  def test_greedy_matching_finds_known_layout_local_pairs
    cycles = {}
    index = 0
    repeat_sets([1, 2], 10).each { cycles[index] = [1, 2]; index += 1 }
    repeat_sets([3, 4], 8).each { cycles[index] = [3, 4]; index += 1 }
    repeat_sets([1, 3], 4).each { cycles[index] = [1, 3]; index += 1 }

    result = IQ3GroupCluster.analyze_partition(
      cycles, expert_bytes: 2_100_000, min_partner_use: 0.8
    )

    assert_equal [[1, 2], [3, 4]], result[:pairs].map { |pair| [pair[:expert_a], pair[:expert_b]] }
    assert_equal 0.8, result[:min_partner_use]
    assert_equal 20, result[:pairs][0][:co_routed_cycles]
    assert_in_delta 0.8, result[:pairs][1][:partner_use_fraction], 1e-12
  end

  def test_pair_read_amplification_counts_one_unused_partner
    cycles = { 0 => [10, 11], 1 => [10, 11], 2 => [10] }
    result = IQ3GroupCluster.analyze_partition(
      cycles, expert_bytes: 100, min_partner_use: 0.8
    )

    assert_equal [[10, 11]], result[:pairs].map { |pair| [pair[:expert_a], pair[:expert_b]] }
    assert_equal 500, result[:useful_bytes]
    assert_equal 600, result[:estimated_source_read_bytes]
    assert_in_delta 1.2, result[:read_amplification], 1e-12
  end

  def test_pairs_never_cross_block_pool_partitions
    route_sets = {
      [0, 4, 7] => [11],
      [0, 9, 7] => [22]
    }
    result = IQ3GroupCluster.analyze(route_sets, expert_bytes: 100)

    assert_equal [[0, 4], [0, 9]], result[:partitions].map { |row| [row[:block], row[:pool]] }
    assert result[:partitions].all? { |row| row[:pairs].empty? }
    assert_equal 2, result.dig(:totals, :useful_expert_instances)
    assert_in_delta 1.0, result.dig(:totals, :read_amplification), 1e-12
  end

  def test_slot_trace_parser_filters_request_and_decode_phase
    with_trace do |path|
      records = [
        event('pool_init', pool: 0, blocks: [0], slots: 60, arena_bytes: 1200),
        *route(1, block: 0, pool: 0, cycle: 5, request: 1, phase: 'decode', experts: [2, 1]),
        *route(2, block: 0, pool: 0, cycle: 6, request: 2, phase: 'decode', experts: [9]),
        *route(3, block: 0, pool: 0, cycle: 7, request: 1, phase: 'prefill', experts: [8])
      ]
      write_trace(path, records, gzip: true)

      result = IQ3GroupCluster.load_route_sets(path, request: '1')
      assert_equal({ [0, 0, 5] => [1, 2] }, result)
    end
  end

  def test_trace_footer_and_route_context_must_be_complete
    with_trace do |path|
      records = [
        event('pool_init', pool: 0, blocks: [0]),
        *route(1, block: 0, pool: 0, cycle: 5, request: 1, phase: 'decode', experts: [2])
      ]

      write_trace(path, records, truncated: true)
      assert_raises_with('trace is marked truncated') do
        IQ3GroupCluster.load_route_sets(path)
      end

      write_trace(path, records, footer_events: 1)
      assert_raises_with('event count is missing or incorrect') do
        IQ3GroupCluster.load_route_sets(path)
      end

      write_trace(path, records.reject { |record| record['kind'] == 'route_end' })
      assert_raises_with('unclosed routes') do
        IQ3GroupCluster.load_route_sets(path)
      end
    end
  end

  def test_trace_rejects_route_pool_mismatch_and_bad_pool_membership
    with_trace do |path|
      mismatch = [
        event('pool_init', pool: 0, blocks: [0]),
        event('route_begin', route: 1, block: 0, pool: 0, cycle: 1, request: 1, phase: 'decode'),
        event('route_miss', route: 1, block: 0, pool: 1, expert: 3),
        event('route_end', route: 1)
      ]
      write_trace(path, mismatch)
      assert_raises_with('route block/pool differs from route_begin') do
        IQ3GroupCluster.load_route_sets(path)
      end

      wrong_member = [
        event('pool_init', pool: 0, blocks: [0]),
        *route(1, block: 1, pool: 0, cycle: 1, request: 1, phase: 'decode', experts: [3])
      ]
      write_trace(path, wrong_member)
      assert_raises_with('route block is not a member of pool') do
        IQ3GroupCluster.load_route_sets(path)
      end
    end
  end

  def test_cli_emits_json_and_reports_invalid_threshold
    with_trace do |path|
      records = [
        event('pool_init', pool: 0, blocks: [0]),
        *route(1, block: 0, pool: 0, cycle: 1, request: 1, phase: 'decode', experts: [1, 2])
      ]
      write_trace(path, records)
      script = File.expand_path('../tools/iq3_group_cluster.rb', __dir__)
      stdout, stderr, status = Open3.capture3(
        RbConfig.ruby, script, path, '--expert-bytes', '100', '--min-partner-use', '0.8'
      )
      assert status.success?, stderr
      output = JSON.parse(stdout)
      assert_equal 'exploratory_uncached_source_read_estimate', output['status']
      assert_equal 200, output.dig('totals', 'estimated_source_read_bytes')

      _stdout, error, invalid_status = Open3.capture3(
        RbConfig.ruby, script, path, '--min-partner-use', '1.1'
      )
      refute invalid_status.success?
      assert_match(/between 0 and 1/, error)
    end
  end

  private

  def assert_raises_with(message)
    error = assert_raises(ArgumentError) { yield }
    assert_includes error.message, message
  end

  def with_trace
    Dir.mktmpdir('iq3-group-cluster') do |directory|
      yield File.join(directory, 'trace.jsonl.gz')
    end
  end

  def event(kind, fields = {})
    { 'type' => 'event', 'sequence' => 0, 'kind' => kind }.merge(
      fields.transform_keys(&:to_s)
    )
  end

  def route(id, block:, pool:, cycle:, request:, phase:, experts:)
    [
      event('route_begin', route: id, block: block, pool: pool, cycle: cycle,
                          request: request, phase: phase),
      *experts.map do |expert|
        event('route_miss', route: id, block: block, pool: pool, expert: expert)
      end,
      event('route_end', route: id)
    ]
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
end
