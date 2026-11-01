# frozen_string_literal: true

require 'minitest/autorun'
require 'json'
require 'tempfile'

require_relative '../spec/splash-iq3-expert-prefetch-50tps/tools/iq3_history_replay'

class IQ3HistoryReplayTest < Minitest::Test
  def start(request, cycle, time)
    { type: 'cycle_start', request: request, cycle: cycle, time_ns: time }
  end

  def route(request, cycle, layer, row, time, available, selected, bytes = 10, retained: true)
    { type: 'route', request: request, cycle: cycle, layer: layer, row: row,
      time_ns: time, available_ns: available, selected: selected, expert_bytes: bytes,
      retained: retained }
  end

  def finish(request, cycle, time)
    { type: 'cycle_end', request: request, cycle: cycle, time_ns: time }
  end

  def trace(*args)
    ending = args.pop.fetch(:ending, {}) if args.last.is_a?(Hash) && args.last.keys == [:ending]
    ending ||= {}
    events = args
    file = Tempfile.new('iq3-history')
    file.write(JSON.generate(type: 'begin', version: 1) + "\n")
    events.each { |event| file.write(JSON.generate(event) + "\n") }
    file.write(JSON.generate({ type: 'end', events: events.length, dropped: 0, truncated: false }.merge(ending)) + "\n")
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
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [4]), route('a', 0, 1, 0, 20, 21, [9]), finish('a', 0, 30),
      start('a', 1, 40), route('a', 1, 0, 0, 55, 56, [4]), finish('a', 1, 60)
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
      route('a', 0, 2, 0, 30, 31, [3]), route('a', 0, 3, 0, 50, 51, [4]), finish('a', 0, 60),
      start('a', 1, 70), route('a', 1, 0, 0, 75, 76, [1]), route('a', 1, 1, 0, 76, 77, [2]), finish('a', 1, 80)
    )
    stats = replay(file, ram_budget_bytes: 20, byte_budget_per_cycle: 20,
      read_bytes_per_second: 1_000_000_000).dig(:requests, 'a')
    assert_equal 2, stats[:predicted]
    assert_equal 0, stats[:ready_hits]
    assert_equal 2, stats[:late]
    # Four prior demand reads plus two predictions. The two late routes reuse
    # the predicted reads; they do not enqueue duplicate fallback reads.
    assert_equal 40, stats[:demand_bytes]
    assert_equal 68, stats[:summed_modeled_route_wait_ns]
  ensure
    file&.unlink
  end

  def test_same_cycle_identity_does_not_claim_prefetched_bytes_survived_eviction
    file = trace(
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [1]),
      route('a', 0, 1, 0, 20, 21, [2]), finish('a', 0, 30),
      start('a', 1, 40), route('a', 1, 1, 0, 55, 56, [2]),
      route('a', 1, 0, 0, 56, 57, [1]), finish('a', 1, 60)
    )
    stats = replay(file, ram_budget_bytes: 10, byte_budget_per_cycle: 10).dig(:requests, 'a')
    # Candidate 1 is prefetched then evicted by demand 2 before demand 1.
    # Identity appears in-cycle, so it is not in the narrowly named counter.
    assert_equal 1, stats[:predicted]
    assert_equal 0, stats[:not_selected_same_cycle]
    assert_equal 40, stats[:demand_bytes]
    assert_operator stats[:evictions], :>=, 2
  ensure
    file&.unlink
  end

  def test_prediction_not_selected_now_can_be_used_by_a_later_cycle
    file = trace(
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [1]),
      route('a', 0, 1, 0, 20, 21, [2]), finish('a', 0, 30),
      start('a', 1, 40), finish('a', 1, 45),
      start('a', 2, 51), route('a', 2, 0, 0, 60, 61, [1]), finish('a', 2, 65)
    )
    stats = replay(file, ram_budget_bytes: 10, byte_budget_per_cycle: 10).dig(:requests, 'a')
    assert_equal 1, stats[:not_selected_same_cycle]
    assert_equal 10, stats[:not_selected_same_cycle_candidate_bytes]
    assert_equal 1, stats[:ready_hits] # later cycle used the still-resident prediction
    assert_equal 20, stats[:demand_bytes] # only cycle 0 demand misses read bytes
    report = replay(file, ram_budget_bytes: 10, byte_budget_per_cycle: 10)
    assert_match(/does not imply/, report.dig(:accounting, :not_selected_same_cycle))
    assert_match(/can overlap.*not exposed wall time or throughput/,
      report.dig(:accounting, :summed_modeled_route_wait_ns))
  ensure
    file&.unlink
  end

  def test_in_flight_slots_are_not_evicted_and_speculation_defers_when_full
    file = trace(
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [1], 100), finish('a', 0, 5),
      start('a', 1, 102), route('a', 1, 0, 0, 103, 104, [1], 100),
      route('a', 1, 1, 0, 104, 105, [2], 100), finish('a', 1, 106),
      start('a', 2, 110), route('a', 2, 0, 0, 220, 221, [1], 100), finish('a', 2, 230)
    )
    stats = replay(file, ram_budget_bytes: 100, byte_budget_per_cycle: 100,
      history_cycles: 2).dig(:requests, 'a')
    assert_equal 2, stats[:evictions] # one ready eviction before the deferred read, one demand eviction
    assert_equal 1, stats[:capacity_deferred]
    assert_equal 100, stats[:capacity_deferred_bytes]
    assert_equal 1, stats[:candidate_inflight_shared]
  ensure
    file&.unlink
  end

  def test_unretained_rows_score_but_do_not_enter_continuation_history
    file = trace(
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [7], 10, retained: false),
      route('a', 0, 1, 0, 20, 21, [9]), finish('a', 0, 30),
      start('a', 1, 40), route('a', 1, 0, 0, 70, 71, [7]), finish('a', 1, 75)
    )
    stats = replay(file, ram_budget_bytes: 10, byte_budget_per_cycle: 10).dig(:requests, 'a')
    assert_equal 0, stats[:predicted]
    assert_equal 1, stats[:unretained_rows_excluded_from_history]
    assert_equal 2, stats[:history_rows]
    assert_equal 3, stats[:demands]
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
      start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [2]), route('a', 0, 0, 1, 2, 3, [2]), route('a', 0, 1, 0, 20, 21, [3]), finish('a', 0, 30),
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

  def test_trace_must_have_complete_counted_nontruncated_end_marker
    base = [start('a', 0, 0), route('a', 0, 0, 0, 1, 2, [1]), finish('a', 0, 5)]
    [
      { events: 2 },
      { events: 3, dropped: 1 },
      { events: 3, truncated: true }
    ].each do |ending|
      file = trace(*base, ending: ending)
      error = assert_raises(RuntimeError) { replay(file) }
      assert_match(/end record|event count|dropped records|truncated trace/, error.message)
      file.unlink
    end
  end
end
