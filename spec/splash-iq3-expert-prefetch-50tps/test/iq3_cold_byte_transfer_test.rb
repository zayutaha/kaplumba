# frozen_string_literal: true

require 'json'
require 'fileutils'
require 'minitest/autorun'
require 'tmpdir'
require_relative '../tools/iq3_cold_byte_transfer'

class IQ3ColdByteTransferTest < Minitest::Test
  def bits(value)
    [value].pack('e').unpack1('L<')
  end

  def write_jsonl(path, records)
    File.open(path, 'wb') { |f| records.each { |record| f.write(JSON.generate(record) + "\n") } }
  end

  def fixture
    dir = Dir.mktmpdir('iq3-byte-transfer-')
    scores = [0.0, 9.0, 8.0, 8.0]
    pairs = [{
      'type' => 'pair', 'schema' => 1, 'number' => 1, 'producer_block' => 0,
      'demand_block' => 1, 'feature_timestamp_ns' => 30, 'demand_timestamp_ns' => 50,
      'experts' => 4, 'top_k' => 10, 'verify_rows' => [1],
      'rows' => [
        {'request_id' => 1, 'cycle' => 0, 'lane' => 0, 'logical_position' => 10,
         'active' => true, 'score_bits' => scores.map { |x| bits(x) }, 'labels' => [2]},
        {'request_id' => 1, 'cycle' => 0, 'lane' => 0, 'logical_position' => 11,
         'active' => false, 'score_bits' => [0.0, 0.0, 1.0, 20.0].map { |x| bits(x) }, 'labels' => [3]}
      ]
    }]
    slot_events = [
      {'kind' => 'pool_init', 'timestamp_ns' => 1, 'pool' => 3, 'blocks' => [1]},
      {'kind' => 'read_start', 'timestamp_ns' => 5, 'block' => 1, 'pool' => 3,
       'expert_first' => 0, 'expert_count' => 1, 'projection' => 0, 'piece_from' => 0, 'bytes' => 100},
      {'kind' => 'read_finish', 'timestamp_ns' => 8, 'block' => 1, 'pool' => 3,
       'expert_first' => 0, 'expert_count' => 1, 'projection' => 0, 'piece_from' => 0, 'bytes' => 100},
      {'kind' => 'slot_published', 'timestamp_ns' => 20, 'block' => 1, 'pool' => 3, 'expert' => 0},
      {'kind' => 'route_begin', 'timestamp_ns' => 22, 'route' => 6, 'block' => 1,
       'pool' => 3, 'phase' => 'prefill', 'rows' => 1, 'request' => 1, 'cycle' => 0},
      {'kind' => 'route_miss', 'timestamp_ns' => 23, 'route' => 6, 'block' => 1, 'pool' => 3,
       'expert' => 2, 'request' => '1', 'cycle' => 0},
      {'kind' => 'read_start', 'timestamp_ns' => 25, 'block' => 1, 'pool' => 3,
       'expert_first' => 1, 'expert_count' => 1, 'projection' => 0, 'piece_from' => 0, 'bytes' => 200},
      {'kind' => 'route_begin', 'timestamp_ns' => 49, 'route' => 7, 'block' => 1,
       'pool' => 3, 'phase' => 'decode', 'rows' => 1, 'request' => 1, 'cycle' => 0},
      {'kind' => 'route_miss', 'timestamp_ns' => 50, 'block' => 1, 'pool' => 3,
       'route' => 7, 'expert' => 2, 'request' => '1', 'cycle' => 0},
      {'kind' => 'read_start', 'timestamp_ns' => 51, 'block' => 1, 'pool' => 3,
       'expert_first' => 2, 'expert_count' => 1, 'projection' => 0, 'piece_from' => 0, 'bytes' => 300},
      {'kind' => 'read_start', 'timestamp_ns' => 52, 'block' => 1, 'pool' => 3,
       'expert_first' => 2, 'expert_count' => 1, 'projection' => 0, 'piece_from' => 0, 'bytes' => 300},
      {'kind' => 'read_finish', 'timestamp_ns' => 60, 'block' => 1, 'pool' => 3,
       'expert_first' => 1, 'expert_count' => 1, 'projection' => 0, 'piece_from' => 0, 'bytes' => 200},
      {'kind' => 'read_finish', 'timestamp_ns' => 65, 'block' => 1, 'pool' => 3,
       'expert_first' => 2, 'expert_count' => 1, 'projection' => 0, 'piece_from' => 0, 'bytes' => 300},
      {'kind' => 'read_finish', 'timestamp_ns' => 66, 'block' => 1, 'pool' => 3,
       'expert_first' => 2, 'expert_count' => 1, 'projection' => 0, 'piece_from' => 0, 'bytes' => 300}
    ]
    slots = [{'type' => 'begin', 'version' => 1}]
    slot_events.each_with_index do |event, index|
      slots << event.merge('type' => 'event', 'sequence' => index)
    end
    slots << {'type' => 'end', 'events' => slot_events.length, 'truncated' => false}
    pair_path = File.join(dir, 'pairs.jsonl')
    slots_path = File.join(dir, 'slots.jsonl')
    write_jsonl(pair_path, pairs)
    write_jsonl(slots_path, slots)
    [dir, pair_path, slots_path, slots]
  end

  def test_byte_weighted_score_excludes_resident_inflight_and_inactive_rows_and_deduplicates_extents
    _dir, pairs, slots, = fixture
    report = IQ3ColdByteTransfer.evaluate(pairs, slots, top_ks: [1, 2, 3])
    assert_equal 1, report['pair_count']
    assert_equal 1, report['top_k']['1'][:actionable_miss_keys]
    assert_equal 0, report['top_k']['1'][:matched_miss_bytes]
    assert_equal 1, report['top_k']['2'][:matched_miss_keys]
    assert_equal 300, report['top_k']['2'][:matched_miss_bytes]
    assert_equal 300, report['top_k']['2'][:proposed_cold_bytes]
    assert_equal 1.0, report['top_k']['2']['byte_recall']
    assert_equal 1.0, report['top_k']['2']['known_size_byte_precision']
    assert_equal 1.0, report['top_k']['2']['candidate_size_key_coverage']
    assert_equal 1, report['top_k']['3'][:proposed_cold_keys]
    assert_equal 300, report['top_k']['3'][:proposed_cold_bytes]
    assert_equal 1, report['top_k']['3'][:unknown_candidate_keys]
    assert_equal 14, report['complete_slot_event_count']
  ensure
    FileUtils.remove_entry(_dir) if _dir && File.exist?(_dir)
  end

  def test_rejects_prediction_after_actual_miss
    dir, pairs, slots, records = fixture
    first = JSON.parse(File.readlines(pairs).first)
    first['feature_timestamp_ns'] = 55
    write_jsonl(pairs, [first])
    error = assert_raises(IQ3ColdByteTransfer::Error) do
      IQ3ColdByteTransfer.evaluate(pairs, slots, top_ks: [1])
    end
    assert_match(/does not precede its route miss/, error.message)
  ensure
    FileUtils.remove_entry(dir) if dir && File.exist?(dir)
  end

  def test_rejects_truncated_slot_trace
    dir, pairs, slots, records = fixture
    records[-1]['truncated'] = true
    write_jsonl(slots, records)
    error = assert_raises(IQ3ColdByteTransfer::Error) do
      IQ3ColdByteTransfer.evaluate(pairs, slots, top_ks: [1])
    end
    assert_match(/footer is missing or truncated/, error.message)
  ensure
    FileUtils.remove_entry(dir) if dir && File.exist?(dir)
  end

  def test_nondivisible_extent_group_is_reported_as_unknown_bytes
    dir, pairs, slots, records = fixture
    records.each do |record|
      next unless record['type'] == 'event' && %w[read_start read_finish].include?(record['kind']) && record['expert_first'] == 2
      record['expert_count'] = 2
      record['bytes'] = 301
    end
    write_jsonl(slots, records)
    report = IQ3ColdByteTransfer.evaluate(pairs, slots, top_ks: [2])
    assert_equal 1, report['top_k']['2'][:unknown_miss_keys]
    assert_equal 1, report['top_k']['2'][:actionable_unknown_miss_keys]
    assert_equal 0, report['top_k']['2'][:actionable_miss_bytes]
    assert_equal 1, report['top_k']['2'][:unknown_candidate_keys]
  ensure
    FileUtils.remove_entry(dir) if dir && File.exist?(dir)
  end
end
