# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../tools/t5_equal_bytes_replay'

class T5EqualBytesReplayTest < Minitest::Test
  def test_reuse_distance_boundary_matches_lru_capacity
    profile = T5EqualBytesReplay.reuse_profile(%i[a b a c d a])
    assert_equal 4, profile.fetch(:cold)
    assert_equal 1, profile.fetch(:reuse_distance).fetch(1)
    assert_equal 1, profile.fetch(:reuse_distance).fetch(2)
    assert_equal 6, T5EqualBytesReplay.lru_misses(profile, 1)
    assert_equal 5, T5EqualBytesReplay.lru_misses(profile, 2)
    assert_equal 4, T5EqualBytesReplay.lru_misses(profile, 3)
  end

  def test_empty_training_trace_has_no_misses
    profile = T5EqualBytesReplay.reuse_profile([])
    assert_equal 0, T5EqualBytesReplay.lru_misses(profile, 512)
    assert_equal({}, profile.fetch(:reuse_distance))
  end

  def test_block_and_layout_are_part_of_the_resident_key
    capacities = { 0 => 1, 1 => 1 }
    events = [
      { layout: 0, block: 2, expert: 9 },
      { layout: 0, block: 3, expert: 9 },
      { layout: 0, block: 2, expert: 9 },
      { layout: 1, block: 2, expert: 9 }
    ]
    assert_equal({ 0 => 3, 1 => 1 }, T5EqualBytesReplay.replay_misses(events, capacities))
  end

  def test_warm_seed_preserves_lru_state_but_cold_replay_does_not
    capacities = { 0 => 2 }
    seed = [event(0, 1), event(0, 2)]
    heldout = [event(0, 1), event(0, 3)]
    assert_equal({ 0 => 1 }, T5EqualBytesReplay.replay_misses(heldout, capacities, seed: seed))
    assert_equal({ 0 => 2 }, T5EqualBytesReplay.replay_misses(heldout, capacities))
  end

  def test_allocator_respects_floors_alignment_and_byte_budget
    layouts = [
      layout(0, 512, 514, 3),
      layout(1, 512, 514, 1)
    ]
    training = { 0 => [event(0, 1), event(0, 2), event(0, 1)], 1 => [event(1, 1)] }
    floor_bytes = layouts.sum { |item| item.fetch(:arena_for_slots).call(512) }
    budget = floor_bytes + 32
    result = T5EqualBytesReplay.allocate(layouts: layouts, training: training, budget_bytes: budget)
    assert_operator result.fetch(:arena_bytes), :<=, budget
    assert_equal budget - result.fetch(:arena_bytes), result.fetch(:unused_bytes)
    assert result.fetch(:slots).values.all? { |slots| slots >= 512 }
    assert_operator result.fetch(:slots).values.sum, :>, 1024
    assert_match(/heuristic/, result.fetch(:classification))
  end

  def test_allocator_rejects_budget_below_aligned_floor
    layouts = [layout(0, 512, 512, 1)]
    floor = layouts.first.fetch(:arena_for_slots).call(512)
    error = assert_raises(T5EqualBytesReplay::Error) do
      T5EqualBytesReplay.allocate(layouts: layouts, training: {}, budget_bytes: floor - 1)
    end
    assert_match(/512-slot floor/, error.message)
  end

  def test_replay_rejects_zero_capacity
    error = assert_raises(T5EqualBytesReplay::Error) do
      T5EqualBytesReplay.replay_misses([event(0, 1)], { 0 => 0 })
    end
    assert_match(/capacity must be a positive integer/, error.message)
  end

  def test_live_replay_cannot_lower_the_512_slot_floor
    assert T5EqualBytesReplay.validate_minimum_slots!(512)
    assert T5EqualBytesReplay.validate_minimum_slots!(513)
    error = assert_raises(T5EqualBytesReplay::Error) do
      T5EqualBytesReplay.validate_minimum_slots!(511)
    end
    assert_match(/at least 512/, error.message)
  end

  def test_allocator_has_no_heldout_input
    layouts = [layout(0, 512, 514, 2)]
    training = { 0 => [event(0, 1), event(0, 1), event(0, 2)] }
    first = T5EqualBytesReplay.allocate(layouts: layouts, training: training, budget_bytes: 16_400)
    assert_equal %i[layouts training budget_bytes],
                 T5EqualBytesReplay.method(:allocate).parameters.map(&:last)
    assert_equal 514, first.fetch(:slots).fetch(0)
  end

  def test_trace_pool_must_match_the_whole_status_pool
    trace_pool = { 'pool' => 0, 'slots' => 512, 'arena_bytes' => 32_768, 'blocks' => [1, 2] }
    status_pool = { 'id' => 0, 'slots' => 512, 'arena_bytes' => 32_768, 'blocks' => [1, 2] }
    assert T5EqualBytesReplay.validate_pool_record!(trace_pool, status_pool)
    changed = status_pool.merge('arena_bytes' => 16_384)
    assert_raises(T5EqualBytesReplay::Error) do
      T5EqualBytesReplay.validate_pool_record!(trace_pool, changed)
    end
  end

  private

  def event(block, expert, layout = 0)
    { layout: layout, block: block, expert: expert }
  end

  def layout(id, minimum, maximum, source_bytes)
    {
      id: id,
      min_slots: minimum,
      max_slots: maximum,
      source_bytes: source_bytes,
      arena_for_slots: ->(slots) { ((slots * 31 + 15) / 16) * 16 }
    }
  end
end
