# frozen_string_literal: true

require 'minitest/autorun'
require_relative 'policy_replay'

class ExpertPolicyReplayTest < Minitest::Test
  def ledger(blocks)
    { 'blocks' => blocks.to_h { |block, size| [block.to_s, { 'packed' => size, 'prepared' => size }] } }
  end

  def event(sequence, block, routed, phase: 'decode', rows: 1)
    { 'store' => 1, 'sequence' => sequence, 'phase' => phase, 'block' => block,
      'rows' => rows, 'experts' => 4, 'routed' => routed, 'missing' => routed }
  end

  def test_block_partitions_preserve_another_blocks_hot_slot
    entries = [event(1, 1, [0]), event(2, 2, [0]), event(3, 0, [0]),
               event(4, 0, [1]), event(5, 0, [2]), event(6, 1, [0]), event(7, 2, [0])]
    result = InklingPolicyReplay.per_block_lru(entries, ledger(0 => 10, 1 => 10, 2 => 10),
                                                30, first: 1, last: 7)
    assert_equal 5, result[:misses]
    assert_equal 0, result[:infeasible_stages]
    assert_equal 30, result[:peak_resident]
  end

  def test_per_block_stage_larger_than_quota_is_flagged
    entries = [event(1, 0, [0, 1])]
    result = InklingPolicyReplay.per_block_lru(entries, ledger(0 => 10, 1 => 10),
                                                10, first: 1, last: 1)
    assert_equal 1, result[:infeasible_stages]
    assert_equal 2, result[:misses]
  end

  def test_pins_are_selected_only_from_training_and_count_unpinned_as_misses
    entries = [event(1, 0, [0]), event(2, 0, [0]), event(3, 0, [0]),
               event(4, 0, [1]), event(5, 0, [0, 1])]
    fake_ledger = ledger(0 => 10)
    pins, bytes = InklingPolicyReplay.select_pins(entries, fake_ledger, 10, first: 1, last: 4)
    result = InklingPolicyReplay.pins_only(entries, fake_ledger, pins, first: 5, last: 5)
    assert_equal({ [0, 0] => 10 }, pins)
    assert_equal 10, bytes
    assert_equal 1, result[:misses]
    assert_equal 10, result[:packed_miss_bytes]
  end

  def test_pin_transition_keeps_pinned_and_dynamic_hits_inside_budget
    entries = [event(1, 0, [0]), event(2, 1, [0]), event(3, 0, [0]), event(4, 1, [0])]
    fake_ledger = ledger(0 => 10, 1 => 10)
    pins = { [0, 0] => 10 }
    result = InklingPolicyReplay.pins_plus_lru(entries, fake_ledger, 20, pins, 10,
                                                train_last: 2, first: 3, last: 4)
    assert_equal 0, result[:misses]
    assert_equal 0, result[:infeasible_stages]
    assert_equal 20, result[:peak_resident]
    assert_equal 0, result[:pin_load_packed_bytes]
  end

  def test_three_pass_union_requires_all_three_observed_passes
    entries = []
    sequence = 1
    3.times do |pass|
      (6..17).each do |block|
        ids = pass.zero? ? [0, 1] : pass == 1 ? [1, 2] : [0, 2]
        entries << event(sequence, block, ids, phase: 'prefill', rows: 8)
        sequence += 1
      end
    end
    result = InklingPolicyReplay.loop_union(entries, ledger((6..17).to_a.to_h { |b| [b, 10] }),
                                              first: 1, last: 36, rows: 8)
    assert result[:oracle]
    assert_equal 360, result[:union_prepared_bytes]
    assert_equal 360, result[:experts_seen_in_two_or_more_passes_bytes]
    assert_equal 0, result[:experts_seen_in_all_three_passes_bytes]
  end
end
