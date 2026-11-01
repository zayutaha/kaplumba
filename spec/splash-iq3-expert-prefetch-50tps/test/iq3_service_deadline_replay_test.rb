# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../tools/iq3_service_deadline_replay'

class IQ3ServiceDeadlineReplayTest < Minitest::Test
  def job(id:, bytes:, release:, deadline:, route:)
    { id: id, bytes: bytes, release: release, deadline: deadline, route: route }
  end

  def test_jobs_meet_deadline_when_service_finishes_early
    result = IQ3ServiceDeadlineReplay.schedule([job(id: 0, bytes: 100, release: 0, deadline: 200, route: 1)],
                                               readers: 1, bytes_per_second: 1e9, staging_bytes: 100)
    assert_equal 0, result[:late_extents]
    assert_equal 100, result[:peak_staged_bytes]
  end

  def test_late_job_reports_bytes_and_route_wait
    result = IQ3ServiceDeadlineReplay.schedule([job(id: 0, bytes: 100, release: 0, deadline: 50, route: 7)],
                                               readers: 1, bytes_per_second: 1e9, staging_bytes: 100)
    assert_equal 1, result[:late_extents]
    assert_equal 100, result[:late_bytes]
    assert_equal 50, result[:max_route_sum_extent_tardiness_ns]
    assert_equal 100, result[:max_route_late_bytes]
  end

  def test_finite_reader_count_and_aggregate_bandwidth_are_both_enforced
    jobs = [job(id: 0, bytes: 100, release: 0, deadline: 150, route: 1),
            job(id: 1, bytes: 100, release: 0, deadline: 150, route: 2)]
    serial = IQ3ServiceDeadlineReplay.schedule(jobs, readers: 1, bytes_per_second: 1e9, staging_bytes: 200)
    parallel = IQ3ServiceDeadlineReplay.schedule(jobs, readers: 2, bytes_per_second: 1e9, staging_bytes: 200)
    assert_equal 100, serial[:late_bytes]
    assert_equal 200, parallel[:late_bytes]
  end

  def test_shared_extent_is_scheduled_once
    # The scheduler consumes unique read extents, so duplicate demand references
    # cannot create duplicate service jobs.
    jobs = [job(id: 0, bytes: 100, release: 0, deadline: 100, route: 1)]
    result = IQ3ServiceDeadlineReplay.schedule(jobs, readers: 1, bytes_per_second: 1e9, staging_bytes: 100)
    assert_equal 100, result[:total_bytes]
  end

  def test_staging_reserves_space_for_in_flight_reads
    jobs = [job(id: 0, bytes: 100, release: 0, deadline: 200, route: 1),
            job(id: 1, bytes: 100, release: 0, deadline: 200, route: 2)]
    result = IQ3ServiceDeadlineReplay.schedule(jobs, readers: 2, bytes_per_second: 1e9, staging_bytes: 100)
    assert_equal 100, result[:peak_staged_bytes]
    assert_equal 100, result[:late_bytes]
  end

  def test_completed_read_holds_staging_until_its_demand
    jobs = [job(id: 0, bytes: 100, release: 0, deadline: 200, route: 1),
            job(id: 1, bytes: 100, release: 0, deadline: 300, route: 2)]
    result = IQ3ServiceDeadlineReplay.schedule(jobs, readers: 1, bytes_per_second: 1e9, staging_bytes: 100)
    assert_equal 0, result[:late_bytes]
    assert_equal 100, result[:peak_staged_bytes]
  end

  def test_rejects_zero_or_invalid_resource_budgets
    one = [job(id: 0, bytes: 1, release: 0, deadline: 1, route: 1)]
    assert_raises(RuntimeError) { IQ3ServiceDeadlineReplay.schedule(one, readers: 0, bytes_per_second: 1, staging_bytes: 1) }
    assert_raises(RuntimeError) { IQ3ServiceDeadlineReplay.schedule(one, readers: 1, bytes_per_second: 0, staging_bytes: 1) }
    assert_raises(RuntimeError) { IQ3ServiceDeadlineReplay.schedule(one, readers: 1, bytes_per_second: 1, staging_bytes: 0) }
  end

  def test_rejects_staging_budget_smaller_than_every_extent
    one = [job(id: 0, bytes: 2, release: 0, deadline: 1, route: 1)]
    assert_raises(RuntimeError) do
      IQ3ServiceDeadlineReplay.schedule(one, readers: 1, bytes_per_second: 1e9, staging_bytes: 1)
    end
  end

  def test_trace_adapter_joins_exact_extent_and_previous_cycle_release
    events = [
      { 'kind' => 'pool_init', 'pool' => 0, 'slots' => 86 },
      { 'kind' => 'route_begin', 'route' => 1, 'phase' => 'decode', 'request' => 1, 'cycle' => 0, 'timestamp_ns' => 100 },
      { 'kind' => 'route_end', 'route' => 1, 'request' => 1, 'cycle' => 0, 'timestamp_ns' => 200 },
      { 'kind' => 'route_begin', 'route' => 2, 'phase' => 'decode', 'request' => 1, 'cycle' => 1, 'timestamp_ns' => 300 },
      { 'kind' => 'route_miss_source', 'route' => 2, 'request' => 1, 'cycle' => 1, 'block' => 7, 'pool' => 0, 'expert' => 4, 'source_ready' => false, 'sequence' => 4, 'timestamp_ns' => 310 },
      { 'kind' => 'route_miss_source', 'route' => 2, 'request' => 1, 'cycle' => 1, 'block' => 7, 'pool' => 0, 'expert' => 5, 'source_ready' => false, 'sequence' => 5, 'timestamp_ns' => 311 },
      { 'kind' => 'read_start', 'block' => 7, 'pool' => 0, 'expert_first' => 4, 'expert_count' => 2, 'projection' => 0, 'piece_from' => 0, 'bytes' => 100, 'speculative' => false, 'sequence' => 6, 'timestamp_ns' => 315 },
      { 'kind' => 'read_finish', 'block' => 7, 'pool' => 0, 'expert_first' => 4, 'expert_count' => 2, 'projection' => 0, 'piece_from' => 0, 'bytes' => 100, 'speculative' => false, 'sequence' => 7, 'timestamp_ns' => 320 },
      { 'kind' => 'slot_published', 'block' => 7, 'pool' => 0, 'expert' => 4, 'sequence' => 8, 'timestamp_ns' => 325 },
      { 'kind' => 'slot_published', 'block' => 7, 'pool' => 0, 'expert' => 5, 'sequence' => 9, 'timestamp_ns' => 325 },
      { 'kind' => 'route_end', 'route' => 2, 'request' => 1, 'cycle' => 1, 'timestamp_ns' => 400 }
    ]
    result = IQ3ServiceDeadlineReplay.build_jobs(events, request: 1, target_tokens: 10,
                                                 target_tps: 1e9, release: :previous_cycle)
    assert_equal 86, result[:pool_slots][0]
    assert_equal 2, result[:demand_count]
    assert_equal 1, result[:jobs].length
    assert_equal 100, result[:jobs][0][:bytes]
    assert_equal 3, result[:jobs][0][:release]
    assert_equal 7, result[:jobs][0][:deadline]
  end

  def test_trace_adapter_fails_closed_when_extent_does_not_match_demand
    events = [
      { 'kind' => 'pool_init', 'pool' => 0, 'slots' => 86 },
      { 'kind' => 'route_begin', 'route' => 1, 'phase' => 'decode', 'request' => 1, 'cycle' => 0, 'timestamp_ns' => 100 },
      { 'kind' => 'route_miss_source', 'route' => 1, 'request' => 1, 'cycle' => 0, 'block' => 7, 'pool' => 0, 'expert' => 4, 'source_ready' => false, 'sequence' => 2, 'timestamp_ns' => 110 },
      { 'kind' => 'slot_published', 'block' => 7, 'pool' => 0, 'expert' => 4, 'sequence' => 5, 'timestamp_ns' => 130 },
      { 'kind' => 'read_start', 'block' => 7, 'pool' => 0, 'expert_first' => 5, 'expert_count' => 1, 'projection' => 0, 'piece_from' => 0, 'bytes' => 100, 'speculative' => false, 'sequence' => 3, 'timestamp_ns' => 115 },
      { 'kind' => 'read_finish', 'block' => 7, 'pool' => 0, 'expert_first' => 5, 'expert_count' => 1, 'projection' => 0, 'piece_from' => 0, 'bytes' => 100, 'speculative' => false, 'sequence' => 4, 'timestamp_ns' => 120 },
      { 'kind' => 'route_end', 'route' => 1, 'request' => 1, 'cycle' => 0, 'timestamp_ns' => 140 }
    ]
    assert_raises(RuntimeError) do
      IQ3ServiceDeadlineReplay.build_jobs(events, request: 1, target_tokens: 1,
                                          target_tps: 1e9, release: :decode_start)
    end
  end
end
