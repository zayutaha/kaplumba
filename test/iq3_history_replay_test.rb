# frozen_string_literal: true

require 'minitest/autorun'
require 'json'
require 'tempfile'

require_relative '../spec/splash-iq3-expert-prefetch-50tps/tools/iq3_history_replay'

class IQ3HistoryReplayTest < Minitest::Test
  def start(request, cycle, time)
    { type: 'cycle_start', request: request, cycle: cycle, time_ns: time }
  end

  def route(request, cycle, layer, row, time, available, selected, bytes = 10)
    { type: 'route', request: request, cycle: cycle, layer: layer, row: row,
      time_ns: time, available_ns: available, selected: selected, expert_bytes: bytes }
  end

  def finish(request, cycle, time)
    { type: 'cycle_end', request: request, cycle: cycle, time_ns: time }
  end

  def trace(*events)
    file = Tempfile.new('iq3-history')
    file.write(JSON.generate(type: 'begin', version: 1) + "\n")
    events.each { |event| file.write(JSON.generate(event) + "\n") }
    file.write(JSON.generate(type: 'end') + "\n")
    file.close
    file
  end

  def replay(file, **overrides)
    IQ3HistoryReplay.replay(file.path,
      **{ ram_budget_bytes: 100, byte_budget_per_cycle: 100,
          read_bytes_per_second: 1_000_000_000, history_cycles: 1 }.merge(overrides))
  end

  def test_only_previous_completed_cycle_drives_candidates_and_is_timely
    file = trace(
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [4]), route('a', 0, 1, 0, 2, 3, [9]), finish('a', 0, 5),
      start('a', 1, 30), route('a', 1, 0, 0, 45, 46, [4]), finish('a', 1, 50)
    )
    report = replay(file, ram_budget_bytes: 10, byte_budget_per_cycle: 10)
    assert_equal 1, report.dig(:requests, 'a', :predicted)
    assert_equal 1, report.dig(:requests, 'a', :ready_hits)
    assert_equal 0, report.dig(:requests, 'a', :late)
  ensure
    file&.unlink
  end

  def test_current_cycle_labels_are_not_used_to_predict_that_cycle
    file = trace(start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [8]), finish('a', 0, 5))
    assert_equal 0, replay(file).dig(:requests, 'a', :predicted)
  ensure
    file&.unlink
  end

  def test_candidate_readiness_uses_timestamp_and_serial_byte_service
    file = trace(
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [1]), route('a', 0, 1, 0, 2, 3, [2]),
      route('a', 0, 2, 0, 3, 4, [3]), route('a', 0, 3, 0, 4, 5, [4]), finish('a', 0, 6),
      start('a', 1, 45), route('a', 1, 0, 0, 46, 47, [1]), route('a', 1, 1, 0, 47, 48, [2]), finish('a', 1, 50)
    )
    stats = replay(file, ram_budget_bytes: 20, byte_budget_per_cycle: 20,
      read_bytes_per_second: 1_000_000_000).dig(:requests, 'a')
    assert_equal 2, stats[:predicted]
    assert_equal 0, stats[:ready_hits]
    assert_equal 2, stats[:late]
  ensure
    file&.unlink
  end

  def test_history_and_cache_reset_at_request_boundary
    file = trace(
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [3]), finish('a', 0, 5),
      start('b', 0, 10), route('b', 0, 0, 0, 11, 12, [3]), finish('b', 0, 15)
    )
    report = replay(file)
    assert_equal 0, report.dig(:requests, 'b', :predicted)
    assert_equal 1, report.dig(:requests, 'b', :cold_misses)
  ensure
    file&.unlink
  end

  def test_duplicate_rows_share_one_candidate_but_each_actual_demand_scores
    file = trace(
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [2]), route('a', 0, 0, 1, 2, 3, [2]), route('a', 0, 1, 0, 3, 4, [3]), finish('a', 0, 5),
      start('a', 1, 40), route('a', 1, 0, 0, 55, 56, [2]), route('a', 1, 0, 1, 56, 57, [2]), finish('a', 1, 60)
    )
    stats = replay(file, ram_budget_bytes: 10, byte_budget_per_cycle: 10).dig(:requests, 'a')
    assert_equal 1, stats[:predicted]
    assert_equal 10, stats[:speculative_bytes]
    assert_equal 5, stats[:demands]
    assert_equal 2, stats[:ready_hits]
  ensure
    file&.unlink
  end

  def test_ram_and_per_cycle_byte_budgets_are_enforced
    file = trace(
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [1, 2], 10), finish('a', 0, 5),
      start('a', 1, 30), route('a', 1, 0, 0, 50, 51, [1, 2], 10), finish('a', 1, 55)
    )
    stats = replay(file, ram_budget_bytes: 10, byte_budget_per_cycle: 10).dig(:requests, 'a')
    assert_equal 1, stats[:predicted]
    assert_equal 10, stats[:speculative_bytes]
  ensure
    file&.unlink
  end

  def test_unavailable_future_route_cannot_be_promoted_to_completed_history
    file = trace(
      start('a', 0, 0), route('a', 0, 0, 0, 1, 9, [1]), finish('a', 0, 5)
    )
    error = assert_raises(RuntimeError) { replay(file) }
    assert_match(/availability exceeds cycle end/, error.message)
  ensure
    file&.unlink
  end

  def test_existing_route_trace_without_causal_schema_fails_closed
    file = trace({ type: 'routes', phase: 'decode', block: 0, selected: [1] })
    error = assert_raises(RuntimeError) { replay(file) }
    assert_match(/unsupported record type/, error.message)
  ensure
    file&.unlink
  end
end
