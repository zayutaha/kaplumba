# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'tmpdir'
require_relative '../tools/iq3_two_tier_replay'

class IQ3TwoTierReplayTest < Minitest::Test
  TOOL = File.expand_path('../tools/iq3_two_tier_replay.rb', __dir__)
  REPO = File.expand_path('../../..', __dir__)
  REAL_TRACE = File.join(REPO, 'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz')
  TWO_TIER_RECEIPT = File.join(REPO, 'spec/splash-iq3-sustained-42-47tps/evidence/t0.1-parent/two-tier-hard50.json')

  def trace_rows(accesses)
    rows = []
    sequence = 0
    accesses.each_with_index do |access, index|
      request = access.fetch(:request, '1').to_s
      block = access.fetch(:block, 0)
      cycle = access.fetch(:cycle, index)
      phase = access.fetch(:phase, 'decode')
      experts = access.fetch(:experts)
      route = access.fetch(:route, index + 1)
      rows << event(sequence, 'route_begin', route: route, request: request,
                    block: block, cycle: cycle, phase: phase, rows: 1)
      sequence += 1
      experts.each do |expert|
        rows << event(sequence, 'route_miss', route: route, request: request,
                      block: block, cycle: cycle, expert: expert)
        sequence += 1
      end
      rows << event(sequence, 'route_end', route: route, request: request,
                    block: block, cycle: cycle, demand_count: experts.length)
      sequence += 1
    end
    [{ 'type' => 'begin', 'version' => 1, 'limit_bytes' => 1024 * 1024 }] + rows +
      [{ 'type' => 'end', 'events' => rows.length, 'dropped' => 0, 'truncated' => false }]
  end

  def event(sequence, kind, **fields)
    { 'type' => 'event', 'sequence' => sequence, 'kind' => kind }.merge(fields.transform_keys(&:to_s))
  end

  def write_trace(path, rows, gzip: false)
    File.open(path, 'wb') do |raw|
      if gzip
        writer = Zlib::GzipWriter.new(raw)
        rows.each { |row| writer.write(JSON.generate(row) + "\n") }
        writer.close
      else
        rows.each { |row| raw.write(JSON.generate(row) + "\n") }
      end
    end
    path
  end

  def actual_prediction_fixtures(dir, route_cycle_delta: 0, duplicate_prediction: false,
                                 split_prediction_cycle: false, drop_target_cycle: nil,
                                 moe_context_cycle_delta: 0, moe_context_request_delta: 0)
    slot_path = File.join(dir, 'actual-slot.jsonl')
    moe_path = File.join(dir, 'actual-moe.jsonl')
    slot_events = []
    moe_events = []
    sequence = 0
    actual_experts = [10, 20, 30, 10]

    actual_experts.each_with_index do |actual, cycle|
      source_route = 100 + cycle
      base = 1_000 + cycle * 100
      position = 50 + cycle
      contexts = [[1, cycle, 0, position]]
      slot_events << event(sequence, 'route_begin', route: source_route, request: '1',
                           block: 0, cycle: cycle, phase: 'decode', rows: 1,
                           timestamp_ns: base)
      sequence += 1
      slot_events << event(sequence, 'route_end', route: source_route, request: '1',
                           block: 0, cycle: cycle, demand_count: 0,
                           timestamp_ns: base + 1)
      sequence += 1
      pred_contexts = contexts
      pred_contexts = [[1, cycle, 0, position], [1, cycle + 1, 0, position + 1]] if split_prediction_cycle && cycle.zero?
      prediction = event(sequence, 'shadow_prediction', source_route: source_route,
                         producer_block: 0, demand_block: 1, rows: pred_contexts.length,
                         score_elapsed_ns: 1, verify_rows: [], row_contexts: pred_contexts,
                         candidates: Array.new(pred_contexts.length) { [10] }, timestamp_ns: base + 10)
      slot_events << prediction
      slot_events << Marshal.load(Marshal.dump(prediction)) if duplicate_prediction && cycle.zero?
      sequence += duplicate_prediction && cycle.zero? ? 2 : 1

      target_cycle = cycle + route_cycle_delta
      target_contexts = [[1 + moe_context_request_delta, cycle + moe_context_cycle_delta, 0, position]]
      slot_events << event(sequence, 'route_begin', route: 200 + cycle, request: '1',
                           block: 1, cycle: target_cycle, phase: 'decode', rows: 1,
                           timestamp_ns: base + 20)
      sequence += 1
      slot_events << event(sequence, 'route_miss', route: 200 + cycle, request: '1',
                           block: 1, cycle: target_cycle, expert: actual,
                           timestamp_ns: base + 30)
      sequence += 1
      slot_events << event(sequence, 'route_end', route: 200 + cycle, request: '1',
                           block: 1, cycle: target_cycle, demand_count: 1,
                           timestamp_ns: base + 31)
      sequence += 1

      unless drop_target_cycle == cycle
        moe_events << {
          'type' => 'routes', 'number' => cycle, 'timestamp_ns' => base + 15,
          'block' => 1, 'phase' => 'decode', 'rows' => 1, 'experts' => 64,
          'top_k' => 1, 'shared_slices' => 0, 'verify_rows' => [],
          'selected' => [actual], 'row_contexts' => target_contexts
        }
      end
    end

    write_trace(slot_path, [{ 'type' => 'begin', 'version' => 1, 'limit_bytes' => 1024 * 1024 }] +
                            slot_events + [{ 'type' => 'end', 'events' => slot_events.length,
                                             'dropped' => 0, 'truncated' => false }])
    write_trace(moe_path, [{ 'type' => 'begin', 'version' => 1, 'limit_bytes' => 1024 * 1024 }] +
                           moe_events + [{ 'type' => 'end', 'routes' => moe_events.length,
                                            'dropped' => 0, 'truncated' => false }])
    [slot_path, moe_path]
  end

  def run_replay(path, **options)
    IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: 1,
                            slot_bytes: 100, request: 'all', phase: 'all', **options)
  end

  def test_tiny_replay_counts_l1_l2_ssd_and_evictions_exactly
    Dir.mktmpdir do |dir|
      path = write_trace(File.join(dir, 'tiny.jsonl'), trace_rows([
        { cycle: 0, experts: [10] },
        { cycle: 1, experts: [20] },
        { cycle: 2, experts: [10] },
        { cycle: 3, experts: [10] },
        { cycle: 4, experts: [30] }
      ]))

      result = run_replay(path).fetch(:results).first
      assert_equal 5, result[:scored_accesses]
      assert_equal 1, result[:l1_hits]
      assert_equal 4, result[:l1_misses]
      assert_equal 1, result[:l2_hits]
      assert_equal 3, result[:ssd_misses]
      assert_equal 3, result[:l1_evictions]
      assert_equal 1, result[:l2_evictions]
      assert_equal 300, result[:ssd_bytes_estimate]
      assert_equal 200, result[:total_cache_bytes]
    end
  end

  def test_real_trace_reproduces_saved_request_isolated_two_tier_row
    expected = JSON.parse(File.read(TWO_TIER_RECEIPT)).fetch('results').find do |row|
      row['c1_per_block'] == 60 && row['c2_slots'] == 3500
    end
    refute_nil expected, 'saved 60/3,500 comparison row is missing'

    actual = IQ3TwoTierReplay.replay(path: REAL_TRACE, l1_slots: 60, l2_slots: 3500,
                                     slot_bytes: 2_100_000, request: '1', phase: 'decode')[:results].first
    assert_equal expected['scored_l1_misses'], actual[:l1_misses]
    assert_equal expected['l2_hits_of_l1_misses'], actual[:l2_hits]
    assert_equal expected['ssd_demand_misses'], actual[:ssd_misses]
    assert_equal expected['ssd_bytes_estimate'], actual[:ssd_bytes_estimate]
  end

  def test_zero_l2_capacity_is_an_l1_only_cache
    Dir.mktmpdir do |dir|
      path = write_trace(File.join(dir, 'l1-only.jsonl'), trace_rows([
        { experts: [10] }, { experts: [20] }, { experts: [10] }
      ]))
      result = IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: 0,
                                       slot_bytes: 8, request: '1', phase: 'all')[:results].first
      assert_equal 3, result[:scored_accesses]
      assert_equal 0, result[:l2_hits]
      assert_equal 3, result[:ssd_misses]
      assert_equal 8, result[:total_cache_bytes]
    end
  end

  def test_phase_selection_scores_decode_but_prefill_warms_cache
    Dir.mktmpdir do |dir|
      path = write_trace(File.join(dir, 'phase.jsonl'), trace_rows([
        { cycle: 0, phase: 'prefill', experts: [10] },
        { cycle: 1, phase: 'decode', experts: [20] },
        { cycle: 2, phase: 'decode', experts: [10] }
      ]))
      result = IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: 1,
                                       slot_bytes: 8, request: '1', phase: 'decode')[:results].first
      assert_equal 2, result[:scored_accesses]
      assert_equal 1, result[:state_warmup_accesses]
      assert_equal 1, result[:l2_hits]
      assert_equal 1, result[:ssd_misses]
    end
  end

  def test_each_request_gets_fresh_l1_and_l2_state
    Dir.mktmpdir do |dir|
      path = write_trace(File.join(dir, 'requests.jsonl'), trace_rows([
        { request: '1', cycle: 0, experts: [10] },
        { request: '1', cycle: 1, experts: [20] },
        { request: '2', cycle: 0, experts: [10] }
      ]))
      results = IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: 1,
                                        slot_bytes: 8, request: 'all', phase: 'all')[:results]
      assert_equal %w[1 2], results.map { |row| row[:request] }
      assert_equal 1, results.last[:ssd_misses]
      assert_equal 0, results.last[:l2_hits]
      assert_equal 2, results.first[:ssd_misses]
    end
  end

  def test_synthetic_prediction_protects_l2_entry_and_is_labeled
    Dir.mktmpdir do |dir|
      path = write_trace(File.join(dir, 'protected.jsonl'), trace_rows([
        { cycle: 0, experts: [10] },
        { cycle: 1, experts: [20] },
        { cycle: 2, experts: [30] },
        { cycle: 3, experts: [10] }
      ]))
      result = IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: 1,
                                       slot_bytes: 8, request: '1', phase: 'all',
                                       coverage: 1.0, precision: 1.0, seed: 9)
      row = result[:results].first
      assert_equal 'synthetic_coverage_precision', result[:prediction_mode]
      assert_equal 9, result[:prediction][:seed]
      assert_equal 1, row[:l2_hits]
      assert_equal 1, row[:protected_insert_drops]
      assert_equal 0, row[:l2_evictions]
      assert_equal 3, row[:ssd_misses]
    end
  end

  def test_synthetic_sampling_is_deterministic_for_a_seed
    Dir.mktmpdir do |dir|
      path = write_trace(File.join(dir, 'predictor.jsonl'), trace_rows([
        { cycle: 0, experts: [1, 2] },
        { cycle: 1, experts: [3, 4] },
        { cycle: 2, experts: [1, 2] },
        { cycle: 3, experts: [5, 6] },
        { cycle: 4, experts: [3, 4] }
      ]))
      args = { coverage: 0.5, precision: 0.5, seed: 42 }
      first = IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: 2,
                                      slot_bytes: 8, request: '1', phase: 'all', **args)
      second = IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: 2,
                                       slot_bytes: 8, request: '1', phase: 'all', **args)
      assert_equal first, second
      assert_equal 'synthetic_coverage_precision', first[:prediction_mode]
    end
  end

  def test_invalid_route_and_truncated_input_are_rejected
    Dir.mktmpdir do |dir|
      missing_end = File.join(dir, 'truncated.jsonl')
      rows = trace_rows([{ experts: [10] }])
      rows.pop
      write_trace(missing_end, rows)
      assert_raises(IQ3TraceValidate::InvalidTrace) do
        IQ3TwoTierReplay.replay(path: missing_end, l1_slots: 1, l2_slots: 0,
                                slot_bytes: 8)
      end

      orphan = File.join(dir, 'orphan.jsonl')
      events = [event(0, 'route_miss', route: 1, request: '1', block: 0,
                      cycle: 0, expert: 10)]
      write_trace(orphan, [{ 'type' => 'begin', 'limit_bytes' => 4096 }] + events +
                          [{ 'type' => 'end', 'events' => 1, 'dropped' => 0, 'truncated' => false }])
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: orphan, l1_slots: 1, l2_slots: 0,
                                slot_bytes: 8)
      end
      assert_includes error.message, 'without route_begin'

      wrong_count = File.join(dir, 'wrong-route-count.jsonl')
      bad_rows = trace_rows([{ experts: [10] }])
      end_route = bad_rows.find { |row| row['kind'] == 'route_end' }
      end_route['demand_count'] = 2
      write_trace(wrong_count, bad_rows)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: wrong_count, l1_slots: 1, l2_slots: 0,
                                slot_bytes: 8)
      end
      assert_includes error.message, 'demand_count=2, observed 1'
    end
  end

  def test_rejects_invalid_capacity_and_unpaired_synthetic_parameters
    Dir.mktmpdir do |dir|
      path = write_trace(File.join(dir, 'valid.jsonl'), trace_rows([{ experts: [10] }]))
      assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: path, l1_slots: 0, l2_slots: 1, slot_bytes: 8)
      end
      assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: -1, slot_bytes: 8)
      end
      assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: 1, slot_bytes: 0)
      end
      assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: 1, slot_bytes: 8,
                                coverage: 0.5)
      end
    end
  end

  def test_cli_requires_explicit_profile_and_emits_json
    Dir.mktmpdir do |dir|
      path = write_trace(File.join(dir, 'cli.jsonl'), trace_rows([{ experts: [10] }]))
      stdout, stderr, status = Open3.capture3(
        RbConfig.ruby, TOOL, path, '--l1-slots', '2', '--l2-slots', '3',
        '--slot-bytes', '64', '--request', '1', '--phase', 'all'
      )
      assert status.success?, stderr
      json = JSON.parse(stdout)
      assert_equal 'none', json['prediction_mode']
      assert_equal 2, json['l1_slots_per_block']
      assert_equal 3, json['l2_slots']
      assert_equal 64, json['slot_bytes']
      assert_equal 1, json.dig('results', 0, 'ssd_misses')

      _out, err, bad_status = Open3.capture3(RbConfig.ruby, TOOL, path)
      refute bad_status.success?
      assert_includes err, '--l1-slots is required'
    end
  end

  def test_observed_universe_must_support_requested_synthetic_precision
    Dir.mktmpdir do |dir|
      path = write_trace(File.join(dir, 'small-universe.jsonl'), trace_rows([
        { cycle: 0, experts: [10] }, { cycle: 1, experts: [10] }
      ]))
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: path, l1_slots: 1, l2_slots: 1, slot_bytes: 8,
                                request: '1', phase: 'all', coverage: 1.0,
                                precision: 0.5, seed: 1)
      end
      assert_includes error.message, 'only 0 observed candidates'
    end
  end

  def test_actual_shadow_predictions_join_exact_rows_and_protect_by_timestamp
    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      result = IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                       slot_bytes: 8, request: '1', phase: 'all',
                                       moe_routes: moe_path)
      row = result[:results].first
      assert_equal 'actual_shadow_prediction', result[:prediction_mode]
      assert_equal 4, result.dig(:prediction, :prediction_events)
      assert_equal 4, result.dig(:prediction, :active_rows)
      assert_in_delta 0.5, result.dig(:prediction, :recall), 1e-12
      assert_in_delta 0.5, result.dig(:prediction, :precision), 1e-12
      assert_equal 1, row[:l2_hits]
      assert_equal 3, row[:ssd_misses]
      assert_equal 1, row[:protected_insert_drops]
    end
  end

  def test_shadow_predictions_require_route_input_and_actual_mode_is_exclusive
    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1, slot_bytes: 8)
      end
      assert_includes error.message, '--moe-routes is required'

      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1, slot_bytes: 8,
                                coverage: 0.5, precision: 0.5, moe_routes: moe_path)
      end
      assert_includes error.message, 'mutually exclusive'
    end
  end

  def test_actual_join_rejects_missing_target_duplicate_and_wrong_cycle
    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir, drop_target_cycle: 1)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'missing exact target route'
    end

    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir, duplicate_prediction: true)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'duplicate shadow_prediction target identity'
    end

    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir, moe_context_cycle_delta: 1)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'request/cycle/row identities differ'
    end
  end

  def test_actual_join_rejects_mixed_cycle_contexts_and_noncausal_target
    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir, split_prediction_cycle: true)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'spans multiple request/cycle scopes'
    end

    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      rows = File.readlines(moe_path).map { |line| JSON.parse(line) }
      rows.find { |row| row['type'] == 'routes' && row['number'] == 0 }['timestamp_ns'] = 1_005
      write_trace(moe_path, rows)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'not later than shadow_prediction'
    end
  end

  def test_actual_cli_emits_join_metrics
    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      stdout, stderr, status = Open3.capture3(
        RbConfig.ruby, TOOL, slot_path, '--l1-slots', '1', '--l2-slots', '1',
        '--slot-bytes', '8', '--request', '1', '--phase', 'all', '--moe-routes', moe_path
      )
      assert status.success?, stderr
      json = JSON.parse(stdout)
      assert_equal 'actual_shadow_prediction', json['prediction_mode']
      assert_equal moe_path, json['moe_routes_input']
      assert_equal 0.5, json.dig('prediction', 'recall')
    end
  end

  def test_actual_mode_rejects_absent_predictions_and_missing_source_route
    Dir.mktmpdir do |dir|
      slot_path = write_trace(File.join(dir, 'no-predictions.jsonl'), trace_rows([{ experts: [10] }]))
      _fixture_slot, moe_path = actual_prediction_fixtures(dir)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, moe_routes: moe_path)
      end
      assert_includes error.message, 'no shadow_prediction events'
    end

    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      rows = File.readlines(slot_path).map { |line| JSON.parse(line) }
      rows.find { |row| row['kind'] == 'shadow_prediction' }['source_route'] = 999
      write_trace(slot_path, rows)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'has no route_begin'
    end
  end

  def test_actual_join_rejects_malformed_candidates_duplicate_target_and_verify_mismatch
    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      rows = File.readlines(slot_path).map { |line| JSON.parse(line) }
      rows.find { |row| row['kind'] == 'shadow_prediction' }['candidates'] = []
      write_trace(slot_path, rows)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'candidates length must equal rows'
    end

    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      rows = File.readlines(moe_path).map { |line| JSON.parse(line) }
      duplicate = rows.find { |row| row['type'] == 'routes' && row['number'] == 0 }.dup
      duplicate['number'] = 99
      rows.insert(-2, duplicate)
      end_record = rows.last
      end_record['routes'] += 1
      write_trace(moe_path, rows)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'duplicate target route identity'
    end

    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      rows = File.readlines(moe_path).map { |line| JSON.parse(line) }
      rows.find { |row| row['type'] == 'routes' && row['number'] == 0 }['verify_rows'] = [1]
      write_trace(moe_path, rows)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'verify_rows does not match route row geometry'
    end
  end

  def test_actual_join_rejects_request_mismatch_demand_mismatch_and_late_prediction
    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir, moe_context_request_delta: 1)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'request/cycle/row identities differ'
    end

    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      rows = File.readlines(slot_path).map { |line| JSON.parse(line) }
      rows.find { |row| row['kind'] == 'route_miss' && row['block'] == 1 }['expert'] = 11
      write_trace(slot_path, rows)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'demand experts differ from target route'
    end

    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      rows = File.readlines(slot_path).map { |line| JSON.parse(line) }
      rows.find { |row| row['kind'] == 'route_miss' && row['block'] == 1 }['timestamp_ns'] = 1_009
      write_trace(slot_path, rows)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'no timestamped causal demand after shadow_prediction'
    end
  end

  def test_actual_moe_trace_rejects_unexpected_data_record_type
    Dir.mktmpdir do |dir|
      slot_path, moe_path = actual_prediction_fixtures(dir)
      rows = File.readlines(moe_path).map { |line| JSON.parse(line) }
      rows.insert(-2, { 'type' => 'unexpected' })
      rows.last['routes'] += 1
      write_trace(moe_path, rows)
      error = assert_raises(IQ3TwoTierReplay::ReplayError) do
        IQ3TwoTierReplay.replay(path: slot_path, l1_slots: 1, l2_slots: 1,
                                slot_bytes: 8, request: '1', phase: 'all', moe_routes: moe_path)
      end
      assert_includes error.message, 'unexpected MoE route trace record type'
    end
  end
end
