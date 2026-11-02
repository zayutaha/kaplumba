# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'tempfile'
require_relative '../tools/iq3_group_physical_gate'

class IQ3GroupPhysicalGateTest < Minitest::Test
  # Scaled layout size keeps the full-matrix physical-byte fixture compact.
  EXPERT_BYTES = 21_000_000
  PAIRS_PER_RUN = 1_500

  def setup
    @records = fixture_records
  end

  def test_full_held_out_context_matrix_passes_both_gates_and_reports_l2
    with_evidence(@records) do |path|
      result = IQ3GroupPhysicalGate.validate(path)
      assert result[:accepted]
      assert result[:gates]['42'][:passed]
      assert result[:gates]['47'][:passed]
      run = result[:profiles]['3584'][:runs].first
      assert_equal 1, run[:grouped_l1_hits]
      assert_equal 1, run[:grouped_l2_hits]
      assert_equal 1_500, run[:source_misses]
      assert_equal 0, run[:retry_physical_bytes_per_128]
      assert_operator run[:speculative_physical_bytes_per_128], :>, 0
      assert_equal run[:demand_physical_bytes_per_128] +
                   run[:speculative_physical_bytes_per_128] +
                   run[:retry_physical_bytes_per_128],
                   run[:total_physical_bytes_per_128]
      assert_operator run[:useful_demand_bytes_per_128], :<=, 11_350_000_000
    end
  end

  def test_rejects_a_128_token_screen_as_short_evidence
    run = @records.find { |record| record['type'] == 'run' }
    run['generated_tokens'] = 128
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/at least 1,024 generated tokens/, error.message)
    end
  end

  def test_rejects_prompt_plus_generation_over_context_limit
    run = @records.find { |record| record['type'] == 'run' && record['prompt_tokens'] == 7_168 }
    run['generated_tokens'] = 1_025
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/exceeds the 8,192-token context limit/, error.message)
    end
  end

  def test_missing_context_mode_cell_fails_the_gate
    remove_run('p7168-sampled')
    with_evidence(@records) do |path|
      result = IQ3GroupPhysicalGate.validate(path)
      refute result[:accepted]
      refute result[:gates]['47'][:passed]
      assert_includes result[:profiles]['3584'][:gates]['47'][:missing_context_modes],
                      { prompt_tokens: 7_168, mode: 'sampled' }
    end
  end

  def test_rejects_unlisted_l2_profile
    run = @records.find { |record| record['type'] == 'run' }
    run['l2_slots'] = 3_450
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/l2_slots must be one of 3400, 3500, 3584/, error.message)
    end
  end

  def test_rejects_missing_block_reservation
    run = @records.find { |record| record['type'] == 'run' }
    run['l1_reservations'].reject! { |reservation| reservation['block'] == 47 }
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/must cover blocks 0\.\.47 exactly/, error.message)
      assert_match(/missing=\[47\]/, error.message)
    end
  end

  def test_rejects_reservation_with_wrong_slot_count
    run = @records.find { |record| record['type'] == 'run' }
    run['l1_reservations'].find { |reservation| reservation['block'] == 12 }['slots'] = 59
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/L1 reservation must be 60 slots per block/, error.message)
    end
  end

  def test_rejects_truncated_footer
    @records.last['truncated'] = true
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/truncated/, error.message)
    end
  end

  def test_rejects_missing_footer
    @records.pop
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/missing end footer/, error.message)
    end
  end

  def test_layout_sized_payload_bytes_are_required
    read = @records.find { |record| record['type'] == 'read' }
    read['payload_bytes'] = EXPERT_BYTES
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/disagrees with layout-sized payload/, error.message)
    end
  end

  def test_retry_bytes_are_charged_and_can_fail_both_byte_budgets
    first_run = @records.find { |record| record['type'] == 'run' }['run_id']
    initial_reads = @records.select do |record|
      record['type'] == 'read' && record['run_id'] == first_run && record['category'] == 'demand'
    end
    retries = initial_reads.map do |read|
      read['result'] = 'failed'
      read.merge('attempt' => 2, 'category' => 'retry', 'result' => 'success')
    end
    @records.insert(-2, *retries)
    with_evidence(@records) do |path|
      result = IQ3GroupPhysicalGate.validate(path)
      refute result[:accepted]
      first = result[:profiles]['3584'][:runs].find { |run| run[:run_id] == first_run }
      assert_equal first[:demand_physical_bytes_per_128],
                   first[:retry_physical_bytes_per_128]
      assert_operator first[:total_physical_bytes_per_128], :>, 15_240_000_000
      refute result[:profiles]['3584'][:gates]['42'][:passed]
    end
  end

  def test_failed_demand_read_without_successful_retry_is_rejected
    read = @records.find { |record| record['type'] == 'read' && record['category'] == 'demand' }
    read['result'] = 'failed'
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/attempts must end in success/, error.message)
    end
  end

  def test_one_used_expert_in_each_pair_exposes_two_x_amplification
    run_id = @records.find { |record| record['type'] == 'run' }['run_id']
    @records.reject! do |record|
      record['run_id'] == run_id &&
        ((record['type'] == 'demand' && %w[l1 l2].include?(record['cache_tier'])) ||
         (record['type'] == 'read' && record['category'] == 'speculative'))
    end
    @records.each do |record|
      next unless record['run_id'] == run_id && %w[demand read].include?(record['type'])
      record['requested_experts'] = [record['group_experts'].first]
    end
    with_evidence(@records) do |path|
      result = IQ3GroupPhysicalGate.validate(path)
      refute result[:accepted]
      run = result[:profiles]['3584'][:runs].find { |item| item[:run_id] == run_id }
      assert_in_delta 2.0, run[:amplification], 0.005
      refute result[:profiles]['3584'][:gates]['42'][:passed]
    end
  end

  def test_rejects_non_held_out_run
    run = @records.find { |record| record['type'] == 'run' }
    run['held_out'] = false
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/prompt must be held out/, error.message)
    end
  end

  def test_rejects_layout_size_changes_within_run
    run_id = @records.find { |record| record['type'] == 'run' }['run_id']
    demand = @records.find { |record| record['type'] == 'demand' && record['run_id'] == run_id && record['cache_tier'] == 'miss' }
    demand['layout'] = 'other-layout'
    with_evidence(@records) do |path|
      error = assert_raises(ArgumentError) { IQ3GroupPhysicalGate.validate(path) }
      assert_match(/group differs from demand/, error.message)
    end
  end

  def test_cli_returns_failure_for_short_gate
    run = @records.find { |record| record['type'] == 'run' }
    run['generated_tokens'] = 128
    with_evidence(@records) do |path|
      _stdout, stderr, status = Open3.capture3('ruby', tool_path, path)
      refute status.success?
      assert_match(/short run/, stderr)
    end
  end

  def test_cli_json_output_passes_requested_42_gate
    with_evidence(@records) do |path|
      stdout, stderr, status = Open3.capture3('ruby', tool_path, '--gate', '42', path)
      assert status.success?, stderr
      result = JSON.parse(stdout)
      assert result.fetch('accepted')
      assert result.fetch('gates').fetch('42').fetch('passed')
      refute result.fetch('gates').key?('47')
    end
  end

  private

  def tool_path
    File.expand_path('../tools/iq3_group_physical_gate.rb', __dir__)
  end

  def remove_run(run_id)
    @records.reject! do |record|
      record['run_id'] == run_id
    end
  end

  def fixture_records
    records = [{
      'type' => 'begin', 'schema' => IQ3GroupPhysicalGate::SCHEMA,
      'model_sha256' => 'a' * 64, 'scope' => 'full_context', 'split' => 'held_out',
      'contexts' => IQ3GroupPhysicalGate::CONTEXTS, 'complete' => true
    }]
    prompts = %w[heldout-a heldout-b heldout-c heldout-a]
    IQ3GroupPhysicalGate::CONTEXTS.each_with_index do |context, context_index|
      IQ3GroupPhysicalGate::MODES.each do |mode|
        run_id = "p#{context}-#{mode}"
        records << {
          'type' => 'run', 'run_id' => run_id,
          'prompt_id' => prompts[context_index], 'prompt_tokens' => context,
          'generated_tokens' => 1_024, 'mode' => mode, 'held_out' => true,
          'trace_complete' => true, 'l2_slots' => 3_584,
          'l1_reservations' => (0...48).map { |block| { 'block' => block, 'slots' => 60 } }
        }
        records << demand_record(run_id, 'hit-l1', 'group-l1', 50_000, 'l1')
        records << demand_record(run_id, 'hit-l2', 'group-l2', 50_002, 'l2')
        if context == 128 && mode == 'greedy'
          records << {
            'type' => 'read', 'run_id' => run_id, 'read_id' => 'prefetch-unused',
            'attempt' => 1, 'category' => 'speculative', 'result' => 'success',
            'block' => 0, 'layout' => 'layout-a', 'group_id' => 'speculative-only',
            'expert_bytes' => EXPERT_BYTES, 'group_experts' => [70_000, 70_001],
            'requested_experts' => [70_000], 'payload_bytes' => EXPERT_BYTES * 2
          }
        end
        PAIRS_PER_RUN.times do |index|
          access_id = "access-#{index}"
          group_id = "pair-#{index}"
          members = [index * 2, index * 2 + 1]
          records << {
            'type' => 'demand', 'run_id' => run_id, 'access_id' => access_id,
            'block' => 0, 'layout' => 'layout-a', 'group_id' => group_id,
            'expert_bytes' => EXPERT_BYTES, 'group_experts' => members,
            'requested_experts' => members, 'cache_tier' => 'miss'
          }
          records << {
            'type' => 'read', 'run_id' => run_id, 'read_id' => "read-#{index}",
            'attempt' => 1, 'category' => 'demand', 'result' => 'success',
            'access_id' => access_id, 'block' => 0, 'layout' => 'layout-a',
            'group_id' => group_id, 'expert_bytes' => EXPERT_BYTES,
            'group_experts' => members, 'requested_experts' => members,
            'payload_bytes' => EXPERT_BYTES * members.length
          }
        end
      end
    end
    records << {
      'type' => 'end', 'events' => 0, 'runs' => 0, 'demands' => 0,
      'reads' => 0, 'dropped' => 0, 'truncated' => false
    }
    records
  end

  def demand_record(run_id, access_id, group_id, expert, cache_tier)
    {
      'type' => 'demand', 'run_id' => run_id, 'access_id' => access_id,
      'block' => 0, 'layout' => 'layout-a', 'group_id' => group_id,
      'expert_bytes' => EXPERT_BYTES, 'group_experts' => [expert, expert + 1],
      'requested_experts' => [expert, expert + 1], 'cache_tier' => cache_tier
    }
  end

  def with_evidence(records)
    records = Marshal.load(Marshal.dump(records))
    footer = records.last
    events = records[1...-1]
    footer['events'] = events.length
    footer['runs'] = events.count { |record| record['type'] == 'run' }
    footer['demands'] = events.count { |record| record['type'] == 'demand' }
    footer['reads'] = events.count { |record| record['type'] == 'read' }
    Tempfile.create(['iq3-group-gate', '.jsonl']) do |file|
      records.each { |record| file.puts(JSON.generate(record)) }
      file.flush
      yield file.path
    end
  end
end
