# frozen_string_literal: true

require 'minitest/autorun'
require 'json'
require 'tmpdir'
require 'fileutils'
require_relative '../tools/iq3_baseline_analysis'

class IQ3BaselineAnalysisTest < Minitest::Test
  def with_fixture
    Dir.mktmpdir('iq3-baseline') do |dir|
      yield dir
    end
  end

  def write_jsonl(path, rows, counter)
    events = [{ type: 'begin', version: 1 }] + rows
    events << { type: 'end', counter => rows.length, dropped: 0, truncated: false }
    File.write(path, events.map(&:to_json).join("\n") + "\n")
  end

  def fixture_run(dir, name, rate_scale: 1, workload: 'short', mode: 'greedy', replicate: 1)
    token_path = File.join(dir, "#{name}-tokens.jsonl")
    cycle_path = File.join(dir, "#{name}-cycles.jsonl")
    token_rows = [
      { type: 'tokens', request: '17', offset: 0, time_ms: 100.0, tokens: [7, 8] },
      { type: 'tokens', request: '17', offset: 2, time_ms: 200.0 * rate_scale, tokens: [9] },
      { type: 'tokens', request: '17', offset: 3, time_ms: 300.0 * rate_scale, tokens: [10, 11] },
      { type: 'request_end', request: '17', emitted: 5, time_ms: 310.0 * rate_scale }
    ]
    cycle_rows = [
      { type: 'cycle', request: '17', cycle: 0, command_wall_ns: 100, gpu_command_span_ns: 80,
        generated_before: 0, host_wait_ns: 20, verified: 4, retained: 2, accepted: 1, output: [7, 8] },
      { type: 'cycle', request: '17', cycle: 1, command_wall_ns: 60, gpu_command_span_ns: 50,
        generated_before: 2, host_wait_ns: 5, verified: 2, retained: 1, accepted: 0, output: [9] },
      { type: 'cycle', request: '17', cycle: 2, command_wall_ns: 70, gpu_command_span_ns: 55,
        generated_before: 3, host_wait_ns: 6, verified: 3, retained: 2, accepted: 1, output: [10, 11] }
    ]
    write_jsonl(token_path, token_rows, 'events')
    write_jsonl(cycle_path, cycle_rows, 'cycles')
    evidence_path = File.join(dir, "#{name}-result.json")
    File.write(evidence_path, { 'status' => 'success', 'finish_reason' => 'length' }.to_json)
    { 'workload' => workload, 'mode' => mode, 'replicate' => replicate, 'tokens' => File.basename(token_path), 'cycles' => File.basename(cycle_path),
      'logical_io_before' => { 'demand_read_bytes' => 100, 'speculative_read_bytes' => 20 },
      'logical_io_after' => { 'demand_read_bytes' => 300, 'speculative_read_bytes' => 80 },
      'completion' => { 'status' => 'success', 'finish_reason' => 'length', 'evidence' => File.basename(evidence_path) } }
  end

  def test_report_keeps_actual_ids_and_separates_logical_io_from_unknown_physical_io
    with_fixture do |dir|
      run = fixture_run(dir, 'one')
      path = File.join(dir, 'manifest.json')
      File.write(path, { runs: [run] }.to_json)
      report = IQ3BaselineAnalysis.analyze(path)
      result = report[:runs].first
      assert_equal [7, 8, 9, 10, 11], result[:token_ids]
      assert_equal 5, result[:token_count]
      assert_equal 3, result[:timed_token_count]
      assert_in_delta 15.0, result[:tokens_per_second], 1e-12 # 3 IDs / 0.2 seconds
      assert_equal({ 'demand_read_bytes' => 200, 'speculative_read_bytes' => 60 }, result[:logical_io_bytes])
      assert_equal 'unknown', result[:physical_storage_bytes]
      assert_equal true, result[:completion][:completion_evidence_matches]
      assert_equal false, result[:completion][:acceptance_proven]
      assert_equal 'not_assessed', report[:acceptance][:status]
      assert_equal false, report[:acceptance][:acceptance_proven]
      refute report.to_json.downcase.include?('physical_ssd_bytes')
    end
  end

  def test_reports_individual_rates_workload_medians_and_median_of_workload_medians
    with_fixture do |dir|
      runs = [fixture_run(dir, 'a', rate_scale: 1, replicate: 1),
              fixture_run(dir, 'b', rate_scale: 2, replicate: 2),
              fixture_run(dir, 'c', rate_scale: 1, workload: 'long', mode: 'sampled', replicate: 1)]
      path = File.join(dir, 'manifest.json')
      File.write(path, { runs: runs }.to_json)
      report = IQ3BaselineAnalysis.analyze(path)
      greedy = report[:workload_summaries].find { |item| item[:mode] == 'greedy' }
      assert_equal 2, greedy[:replicates]
      assert_equal [15.0, 6.0], greedy[:individual_tokens_per_second].map { |item| item[:rate] }
      assert_in_delta 10.5, greedy[:median_tokens_per_second], 1e-12
      assert_equal 10.5, report[:mode_summaries].find { |item| item[:mode] == 'greedy' }[:median_of_workload_medians]
    end
  end

  def test_one_batch_has_no_fabricated_rate
    with_fixture do |dir|
      run = fixture_run(dir, 'one')
      path = File.join(dir, run['tokens'])
      write_jsonl(path, [{ type: 'tokens', request: '17', offset: 0, time_ms: 1.0, tokens: [3] },
                         { type: 'request_end', request: '17', emitted: 1, time_ms: 2.0 }], 'events')
      write_jsonl(File.join(dir, run['cycles']), [{ type: 'cycle', request: '17', cycle: 0, generated_before: 0,
        command_wall_ns: 1, gpu_command_span_ns: 1, host_wait_ns: 0, verified: 1, retained: 1, accepted: 0, output: [3] }], 'cycles')
      state = IQ3BaselineAnalysis.token_request(path)
      assert_nil IQ3BaselineAnalysis.analyze_run(run, dir)[:tokens_per_second]
      assert_equal 'no tokens after first emitted batch', IQ3BaselineAnalysis.analyze_run(run, dir)[:rate_unavailable_reason]
      assert_equal 1, state[:ids].length
    end
  end

  def test_invalid_emitted_ids_offsets_endpoints_and_trace_completeness_fail
    with_fixture do |dir|
      run = fixture_run(dir, 'bad')
      token_path = File.join(dir, run['tokens'])
      cases = [
        [{ type: 'tokens', request: '17', offset: 0, time_ms: 1.0, tokens: [-1] },
         { type: 'request_end', request: '17', emitted: 1, time_ms: 2.0 }, 'token ID'],
        [{ type: 'tokens', request: '17', offset: 1, time_ms: 1.0, tokens: [1] },
         { type: 'request_end', request: '17', emitted: 1, time_ms: 2.0 }, 'offset'],
        [{ type: 'tokens', request: '17', offset: 0, time_ms: 1.0, tokens: [1] },
         { type: 'request_end', request: '17', emitted: 2, time_ms: 2.0 }, 'emitted count'],
        [{ type: 'tokens', request: '17', offset: 0, time_ms: 1.0, tokens: [1] }, 'no end']
      ]
      cases.each do |rows|
        if rows.last == 'no end'
          File.write(token_path, "#{ { type: 'begin', version: 1 }.to_json }\n#{rows[0].to_json}\n")
          expected = 'incomplete trace'
        else
          expected = rows.pop
          write_jsonl(token_path, rows, 'events')
        end
        error = assert_raises(RuntimeError) { IQ3BaselineAnalysis.token_request(token_path) }
        assert_match(/#{Regexp.escape(expected)}/, error.message)
      end
    end
  end

  def test_nonsequential_cycles_bad_output_and_logical_counter_regression_fail
    with_fixture do |dir|
      run = fixture_run(dir, 'bad')
      cycles = File.join(dir, run['cycles'])
      rows = [{ type: 'cycle', request: '17', cycle: 1, generated_before: 0, command_wall_ns: 1, gpu_command_span_ns: 1,
                host_wait_ns: 0, verified: 1, retained: 1, accepted: 0, output: [2] }]
      write_jsonl(cycles, rows, 'cycles')
      all = IQ3BaselineAnalysis.cycle_trace(cycles)
      token_state = { request: '17', ids: [2] }
      assert_match(/nonsequential cycle/, assert_raises(RuntimeError) { IQ3BaselineAnalysis.reconcile_cycles!(token_state, all, cycles) }.message)

      rows[0][:cycle] = 0
      rows[0][:output] = []
      write_jsonl(cycles, rows, 'cycles')
      assert_match(/output IDs/, assert_raises(RuntimeError) { IQ3BaselineAnalysis.cycle_trace(cycles) }.message)

      run['logical_io_after']['demand_read_bytes'] = 99
      assert_match(/monotonic logical I\/O/, assert_raises(RuntimeError) { IQ3BaselineAnalysis.logical_io(run) }.message)
    end
  end

  def test_bad_trace_end_count_dropped_record_and_malformed_json_fail_closed
    with_fixture do |dir|
      path = File.join(dir, 'trace.jsonl')
      row = { type: 'tokens', request: '17', offset: 0, time_ms: 1.0, tokens: [4] }
      write_jsonl(path, [row], 'events')
      records = File.readlines(path, chomp: true).map { |line| JSON.parse(line) }
      records.last['events'] = 2
      File.write(path, records.map(&:to_json).join("\n") + "\n")
      assert_match(/invalid events count/, assert_raises(RuntimeError) { IQ3BaselineAnalysis.token_request(path) }.message)

      records.last['events'] = 1
      records.last['dropped'] = 1
      File.write(path, records.map(&:to_json).join("\n") + "\n")
      assert_match(/dropped records/, assert_raises(RuntimeError) { IQ3BaselineAnalysis.token_request(path) }.message)

      File.write(path, "{not-json}\n")
      assert_match(/malformed JSON/, assert_raises(RuntimeError) { IQ3BaselineAnalysis.token_request(path) }.message)
    end
  end

  def test_cycle_trace_must_match_request_and_reconcile_first_terminal_and_complete_ids
    with_fixture do |dir|
      run = fixture_run(dir, 'reconcile')
      path = File.join(dir, 'manifest.json')
      File.write(path, { runs: [run] }.to_json)
      assert_equal [7, 8, 9, 10, 11], IQ3BaselineAnalysis.analyze(path)[:runs][0][:token_ids]

      cycle_path = File.join(dir, run['cycles'])
      records = File.readlines(cycle_path, chomp: true).map { |line| JSON.parse(line) }
      first = records.find { |row| row['type'] == 'cycle' }
      records.select { |row| row['type'] == 'cycle' }.each { |row| row['request'] = '999' }
      File.write(cycle_path, records.map(&:to_json).join("\n") + "\n")
      error = assert_raises(RuntimeError) { IQ3BaselineAnalysis.analyze(path) }
      assert_match(/no decode cycles match token request 17/, error.message)

      records.select { |row| row['type'] == 'cycle' }.each { |row| row['request'] = '17' }
      first['output'] = [70, 80]
      File.write(cycle_path, records.map(&:to_json).join("\n") + "\n")
      error = assert_raises(RuntimeError) { IQ3BaselineAnalysis.analyze(path) }
      assert_match(/first cycle output does not anchor/, error.message)

      first['output'] = [7, 8]
      records.find { |row| row['type'] == 'cycle' && row['cycle'] == 2 }['output'] = [10, 99]
      File.write(cycle_path, records.map(&:to_json).join("\n") + "\n")
      error = assert_raises(RuntimeError) { IQ3BaselineAnalysis.analyze(path) }
      assert_match(/terminal cycle output does not anchor/, error.message)

      records.find { |row| row['type'] == 'cycle' && row['cycle'] == 2 }['output'] = [10, 11]
      records.find { |row| row['type'] == 'cycle' && row['cycle'] == 1 }['output'] = [99]
      File.write(cycle_path, records.map(&:to_json).join("\n") + "\n")
      error = assert_raises(RuntimeError) { IQ3BaselineAnalysis.analyze(path) }
      assert_match(/cycle output IDs do not exactly match published token IDs/, error.message)

      records.find { |row| row['type'] == 'cycle' && row['cycle'] == 1 }['output'] = [9]
      records.find { |row| row['type'] == 'cycle' && row['cycle'] == 1 }['generated_before'] = 3
      File.write(cycle_path, records.map(&:to_json).join("\n") + "\n")
      error = assert_raises(RuntimeError) { IQ3BaselineAnalysis.analyze(path) }
      assert_match(/does not match published-token offset/, error.message)
    end
  end

  def test_duplicate_run_identity_is_rejected_and_missing_rates_block_aggregates
    with_fixture do |dir|
      full = fixture_run(dir, 'complete')
      path = File.join(dir, 'manifest.json')
      File.write(path, { runs: [full, full] }.to_json)
      error = assert_raises(RuntimeError) { IQ3BaselineAnalysis.analyze(path) }
      assert_match(/duplicate workload\/mode\/replicate/, error.message)

      incomplete = fixture_run(dir, 'incomplete', mode: 'sampled')
      write_jsonl(File.join(dir, incomplete['tokens']), [
        { type: 'tokens', request: '17', offset: 0, time_ms: 1.0, tokens: [4] },
        { type: 'request_end', request: '17', emitted: 1, time_ms: 2.0 }
      ], 'events')
      write_jsonl(File.join(dir, incomplete['cycles']), [{ type: 'cycle', request: '17', cycle: 0,
        generated_before: 0, command_wall_ns: 1, gpu_command_span_ns: 1, host_wait_ns: 0,
        verified: 1, retained: 1, accepted: 0, output: [4] }], 'cycles')
      File.write(path, { runs: [full, incomplete] }.to_json)
      report = IQ3BaselineAnalysis.analyze(path)
      summary = report[:workload_summaries].find { |item| item[:mode] == 'sampled' }
      assert_equal false, summary[:complete]
      assert_nil summary[:median_tokens_per_second]
      assert_equal [1], summary[:incomplete_replicates]
      assert_equal false, report[:mode_summaries].find { |item| item[:mode] == 'sampled' }[:complete]
    end
  end

  def test_missing_finish_reason_proof_is_not_acceptance_evidence
    with_fixture do |dir|
      result = IQ3BaselineAnalysis.completion({ 'completion' => {
      'status' => 'success', 'finish_reason' => 'unknown', 'evidence' => 'unknown'
      } }, dir)
      assert_equal 'success', result[:status]
      assert_equal 'unknown', result[:finish_reason]
      assert_equal false, result[:completion_evidence_matches]
      assert_equal false, result[:acceptance_proven]

      evidence_path = File.join(dir, 'mismatch.json')
      File.write(evidence_path, { 'status' => 'success', 'finish_reason' => 'stop' }.to_json)
      mismatch = IQ3BaselineAnalysis.completion({ 'completion' => {
        'status' => 'success', 'finish_reason' => 'length', 'evidence' => 'mismatch.json'
      } }, dir)
      assert_equal false, mismatch[:completion_evidence_matches]
      assert_equal false, mismatch[:acceptance_proven]
      assert_match(/mismatch/, mismatch[:evidence_error])
    end
  end

  def test_matching_fabricated_and_cancelled_completion_strings_never_prove_acceptance
    with_fixture do |dir|
      [['success', 'length'], ['cancelled', 'cancelled']].each_with_index do |(status, reason), index|
        filename = "fabricated-#{index}.json"
        File.write(File.join(dir, filename), { 'status' => status, 'finish_reason' => reason }.to_json)
        run = { 'completion' => { 'status' => status, 'finish_reason' => reason, 'evidence' => filename } }
        result = IQ3BaselineAnalysis.completion(run, dir)
        assert_equal true, result[:completion_evidence_matches]
        assert_equal false, result[:acceptance_proven]
      end
    end
  end
end
