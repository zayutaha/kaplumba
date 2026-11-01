# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../tools/iq3_belady_cache_bound'

class IQ3BeladyCacheBoundTest < Minitest::Test
  def test_empty_sequence_has_no_misses
    assert_equal 0, IQ3BeladyCacheBound.misses([], 1)
  end

  def test_capacity_one_counts_each_change_as_a_miss
    assert_equal 3, IQ3BeladyCacheBound.misses(%w[a b a], 1)
  end

  def test_farthest_next_use_beats_lru_on_a_known_sequence
    keys = %w[a b c a b]
    assert_equal 4, IQ3BeladyCacheBound.misses(keys, 2)
  end

  def test_ties_do_not_change_the_miss_count
    assert_equal 4, IQ3BeladyCacheBound.misses(%w[a b c d], 2)
  end

  def test_free_warmup_reduces_scored_misses
    keys = %w[a b c a b c]
    cold = IQ3BeladyCacheBound.misses(keys, 2)
    warm = IQ3BeladyCacheBound.misses(keys, 2, warm_keys: %w[a b])
    assert_equal 4, cold
    assert_equal 2, warm
  end

  def test_replay_scores_only_the_selected_request_and_phase
    trace = {
      pools: { 0 => { slots: 1, arena_bytes: 100, blocks: [0] } },
      accesses: [
        [0, 0, 1, 0, 'prefill', true],
        [0, 0, 1, 1, 'decode', false],
        [0, 0, 2, 1, 'decode', true],
        [0, 0, 3, 2, 'decode', true]
      ]
    }

    result = IQ3BeladyCacheBound.replay(trace, request: 1, phase: 'decode', capacities: [1])
    assert_equal 2, result[:profiles].first[:scored_accesses]
    assert_equal 1, result[:profiles].first[:full_trace_belady_misses]
    assert_equal 1, result[:profiles].first[:free_warmup_belady_misses]
    assert_equal 1, result[:observed_arc_misses]
    assert_equal 100, result[:observed_arc_proxy_bytes]
  end

  def test_rejects_invalid_capacity_and_mismatched_scores
    assert_raises(RuntimeError) { IQ3BeladyCacheBound.misses(%w[a], 0) }
    assert_raises(RuntimeError) { IQ3BeladyCacheBound.scored_miss_count(%w[a], [], 1) }
  end

  def test_replay_rejects_invalid_request_phase_and_capacity_list
    trace = { pools: {}, accesses: [] }
    assert_raises(RuntimeError) { IQ3BeladyCacheBound.replay(trace, request: -1, phase: 'decode', capacities: [1]) }
    assert_raises(RuntimeError) { IQ3BeladyCacheBound.replay(trace, request: 1, phase: 'bad', capacities: [1]) }
    assert_raises(RuntimeError) { IQ3BeladyCacheBound.replay(trace, request: 1, phase: 'decode', capacities: []) }
  end
end
