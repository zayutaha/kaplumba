#!/usr/bin/env ruby
# frozen_string_literal: true

require 'minitest/autorun'
require 'json'
require 'tempfile'
require 'zlib'
require_relative '../tools/iq3_slot_cache_replay'

class IQ3SlotCacheReplayTest < Minitest::Test
  def event(sequence, kind, fields = {})
    { 'type' => 'event', 'sequence' => sequence, 'kind' => kind }.merge(fields)
  end

  def trace_file(records, gzip: false, ending: nil)
    file = Tempfile.new(['iq3-slot-trace', gzip ? '.jsonl.gz' : '.jsonl'])
    lines = [{ 'type' => 'begin', 'version' => 1 }].concat(records)
    lines << (ending || { 'type' => 'end', 'events' => records.length, 'truncated' => false })
    content = lines.map { |r| JSON.generate(r) + "\n" }.join
    if gzip
      writer = Zlib::GzipWriter.new(file)
      writer.write(content)
      writer.close
    else
      file.write(content)
      file.flush
    end
    file
  end

  def valid_records
    [
      event(0, 'pool_init', 'pool' => 0, 'slots' => 2, 'arena_bytes' => 200, 'blocks' => [0]),
      event(1, 'pool_init', 'pool' => 1, 'slots' => 1, 'arena_bytes' => 60, 'blocks' => [1]),
      event(2, 'route_begin', 'route' => 1, 'block' => 0, 'request' => 2, 'cycle' => 0, 'phase' => 'decode'),
      event(3, 'route_hit', 'route' => 1, 'block' => 0, 'expert' => 1),
      event(4, 'route_begin', 'route' => 2, 'block' => 0, 'request' => 2, 'cycle' => 0, 'phase' => 'decode'),
      event(5, 'route_hit', 'route' => 2, 'block' => 0, 'expert' => 2),
      event(6, 'route_begin', 'route' => 3, 'block' => 1, 'request' => 2, 'cycle' => 0, 'phase' => 'prefill'),
      event(7, 'route_miss', 'route' => 3, 'block' => 1, 'expert' => 9),
      event(8, 'route_begin', 'route' => 4, 'block' => 0, 'request' => 7, 'cycle' => 0, 'phase' => 'decode'),
      event(9, 'route_hit', 'route' => 4, 'block' => 0, 'expert' => 1),
      event(10, 'route_begin', 'route' => 5, 'block' => 0, 'request' => 7, 'cycle' => 1, 'phase' => 'decode'),
      event(11, 'route_miss', 'route' => 5, 'block' => 0, 'expert' => 3),
      event(12, 'route_begin', 'route' => 6, 'block' => 0, 'request' => 7, 'cycle' => 2, 'phase' => 'decode'),
      event(13, 'route_hit', 'route' => 6, 'block' => 0, 'expert' => 1),
      event(14, 'route_begin', 'route' => 7, 'block' => 0, 'request' => 7, 'cycle' => 3, 'phase' => 'decode'),
      event(15, 'route_miss', 'route' => 7, 'block' => 0, 'expert' => 2),
      event(16, 'route_begin', 'route' => 8, 'block' => 1, 'request' => 7, 'cycle' => 0, 'phase' => 'decode'),
      event(17, 'route_miss', 'route' => 8, 'block' => 1, 'expert' => 10)
    ]
  end

  def test_replays_raw_and_gzip_trace_with_pool_and_request_isolation
    files = []
    [false, true].each do |gzip|
      file = trace_file(valid_records, gzip: gzip)
      files << file
      trace = IQ3SlotCacheReplay.parse(file.path)
      result = IQ3SlotCacheReplay.replay(trace, request: 7, phase: 'decode', capacities: [2, 3])
      assert_equal 2, result[:observed_hits]
      assert_equal 3, result[:observed_misses]
      assert_equal [3, 2], result[:lru_profiles].map { |p| p[:lru_misses] }
      assert_equal [260, 160], result[:lru_profiles].map { |p| p[:slot_byte_proxy_misses] }
      assert_equal [320, 480], result[:lru_profiles].map { |p| p[:expert_arena_bytes] }
      assert_includes result[:scope], 'physical storage bytes and throughput are unknown'
    end
  ensure
    files&.each(&:unlink)
  end

  def test_rejects_missing_end_and_truncated_trace
    files = []
    file = trace_file(valid_records)
    files << file
    lines = File.readlines(file.path)
    file.rewind
    file.truncate(0)
    file.write(lines[0...-1].join)
    file.flush
    error = assert_raises(RuntimeError) { IQ3SlotCacheReplay.parse(file.path) }
    assert_match(/missing end record/, error.message)
    file = trace_file(valid_records, ending: { 'type' => 'end', 'events' => valid_records.length,
                                               'truncated' => true })
    files << file
    error = assert_raises(RuntimeError) { IQ3SlotCacheReplay.parse(file.path) }
    assert_match(/truncated trace/, error.message)

    file = trace_file(valid_records)
    files << file
    File.open(file.path, 'a') { |f| f.puts JSON.generate(event(valid_records.length, 'ignored')) }
    error = assert_raises(RuntimeError) { IQ3SlotCacheReplay.parse(file.path) }
    assert_match(/after end/, error.message)
  ensure
    files&.each(&:unlink)
  end

  def test_rejects_event_count_sequence_and_pool_identity_errors
    files = []
    file = trace_file(valid_records, ending: { 'type' => 'end', 'events' => 1, 'truncated' => false })
    files << file
    assert_match(/event count/, assert_raises(RuntimeError) { IQ3SlotCacheReplay.parse(file.path) }.message)

    records = valid_records
    records[4] = event(99, 'route_begin', 'route' => 2, 'block' => 0, 'request' => 2,
                       'cycle' => 0, 'phase' => 'decode')
    file = trace_file(records)
    files << file
    assert_match(/nonsequential/, assert_raises(RuntimeError) { IQ3SlotCacheReplay.parse(file.path) }.message)
  ensure
    files&.each(&:unlink)
  end

  def test_rejects_dangling_route_and_block_mismatch
    files = []
    records = valid_records
    records[9] = event(9, 'route_hit', 'route' => 999, 'block' => 0, 'expert' => 1)
    file = trace_file(records)
    files << file
    assert_match(/unknown route/, assert_raises(RuntimeError) { IQ3SlotCacheReplay.parse(file.path) }.message)

    records = valid_records
    records[9] = event(9, 'route_hit', 'route' => 4, 'block' => 1, 'expert' => 1)
    file = trace_file(records)
    files << file
    assert_match(/block mismatch/, assert_raises(RuntimeError) { IQ3SlotCacheReplay.parse(file.path) }.message)

    records = valid_records
    records.insert(10, event(10, 'route_hit', 'route' => 4, 'block' => 0, 'expert' => 1))
    records.each_with_index { |record, i| record['sequence'] = i }
    file = trace_file(records)
    files << file
    assert_match(/duplicate expert access/, assert_raises(RuntimeError) { IQ3SlotCacheReplay.parse(file.path) }.message)
  ensure
    files&.each(&:unlink)
  end

  def test_rejects_duplicate_pool_membership_and_invalid_capacities
    files = []
    records = valid_records
    records.insert(2, event(2, 'pool_init', 'pool' => 2, 'slots' => 3, 'arena_bytes' => 300, 'blocks' => [0]))
    records.each_with_index { |record, i| record['sequence'] = i }
    file = trace_file(records)
    files << file
    assert_match(/multiple pools/, assert_raises(RuntimeError) { IQ3SlotCacheReplay.parse(file.path) }.message)

    records = valid_records
    records[1] = event(1, 'pool_init', 'pool' => 0, 'slots' => 1, 'arena_bytes' => 60, 'blocks' => [1])
    file = trace_file(records)
    files << file
    assert_match(/duplicate pool/, assert_raises(RuntimeError) { IQ3SlotCacheReplay.parse(file.path) }.message)

    trace_file_handle = trace_file(valid_records)
    files << trace_file_handle
    trace = IQ3SlotCacheReplay.parse(trace_file_handle.path)
    assert_match(/capacities/, assert_raises(RuntimeError) do
      IQ3SlotCacheReplay.replay(trace, request: 7, phase: 'decode', capacities: [0])
    end.message)
  ensure
    files&.each(&:unlink)
  end
end
