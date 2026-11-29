# frozen_string_literal: true

require 'minitest/autorun'
require_relative 'replay_routes'

class InklingRouteReplayTest < Minitest::Test
  LEDGER = { 'experts' => 4, 'blocks' => {
    '0' => { 'packed' => 8, 'prepared' => 10 },
    '1' => { 'packed' => 12, 'prepared' => 20 }
  } }.freeze

  def route(sequence, block, routed, missing = routed, store: 1, phase: 'decode')
    'inkling_expert_route ' + JSON.generate(
      store: store, sequence: sequence, block: block, rows: routed.length + 1,
      experts: 4, phase: phase, routed: routed, missing: missing
    )
  end

  def replay(*events, budget: 30, **options)
    InklingRouteReplay.replay(events, LEDGER, budget: budget, **options)
  end

  def test_stage_protects_a_hit_listed_after_a_miss
    result = replay(route(1, 0, [0, 1, 2]), route(2, 0, [3, 0], [3]),
                    route(3, 0, [0], []))
    decode = result[:phases].fetch('decode')
    assert_equal({ 0 => 1, 1 => 1, 3 => 1 }, decode[:estimated_stage_misses])
    assert_equal 32, decode[:estimated_packed_bytes]
    assert_equal 30, result[:peak_prepared_residency]
  end

  def test_byte_budget_uses_prepared_sizes_and_counts_native_misses
    result = replay(route(1, 0, [0, 1], [0, 1], phase: 'prefill'),
                    route(2, 1, [0]), route(3, 0, [0, 1], [0, 1]),
                    route(4, 1, [0], []))
    decode = result[:phases].fetch('decode')
    assert_equal 30, result[:peak_prepared_residency]
    assert_equal 3, decode[:observed_misses]
    assert_equal 3, decode[:estimated_misses]
    assert_equal 32, decode[:estimated_packed_bytes]
  end

  def test_scored_window_starts_with_prior_residency_and_ignores_later_stages
    result = replay('unrelated log', route(1, 0, [1], [1], phase: 'prefill'),
                    route(1, 1, [0], [0], store: 2), route(2, 0, [1], []),
                    route(3, 1, [0, 1, 2]), store: 1, first: 2, last: 2)
    assert_equal 0, result[:phases].fetch('prefill')[:stages]
    assert_equal({ 0 => 1 }, result[:phases].fetch('decode')[:estimated_stage_misses])
  end

  def test_rejects_dropped_or_truncated_events
    dropped = assert_raises(ArgumentError) { replay(route(1, 0, [1]), route(3, 0, [1])) }
    assert_match(/sequence 3, expected 2/, dropped.message)
    truncated = assert_raises(ArgumentError) { replay(route(1, 0, [1]), last: 2) }
    assert_match(/trace ended at sequence 1/, truncated.message)
  end

  def test_rejects_impossible_stage_and_invalid_ids
    size = assert_raises(ArgumentError) { replay(route(1, 1, [0, 1])) }
    assert_match(/routed set requires 40 bytes/, size.message)
    id = assert_raises(ArgumentError) { replay(route(1, 0, [0], [2])) }
    assert_match(/ordered route subset/, id.message)
    assert_raises(ArgumentError) { replay(route(1, 0, [0, 0])) }
    assert_raises(ArgumentError) { replay(route(1, 0, [4])) }
  end

  def test_pinned_checkpoint_totals
    ledger = JSON.parse(File.read(File.join(__dir__, 'inkling-expert-sizes.json')))
    blocks = ledger.fetch('blocks').values
    assert_equal 24, blocks.length
    assert_equal 9_523_298_304, blocks.sum { |block| block.fetch('packed') } * ledger.fetch('experts')
    assert_equal 9_735_634_944, blocks.sum { |block| block.fetch('prepared') } * ledger.fetch('experts')
  end
end
