# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'tmpdir'
require_relative '../tools/iq3_profile_sweep'

class IQ3ProfileSweepTest < Minitest::Test
  SPEC_DIR = File.expand_path('..', __dir__)
  TOOL = File.join(SPEC_DIR, 'tools', 'iq3_profile_sweep.rb')
  LAYOUT_INPUTS = File.join(SPEC_DIR, 'evidence/t0.3-memory/layout-inputs.json')

  def write_trace(path, pid: nil)
    events = []
    sequence = 0
    accesses = (0..60).to_a + [0]
    accesses.each_with_index do |expert, cycle|
      events << event(sequence, 'route_begin', route: cycle + 1, request: 'r1',
                      block: 0, cycle: cycle, phase: 'decode', rows: 1)
      sequence += 1
      events << event(sequence, 'route_miss', route: cycle + 1, request: 'r1',
                      block: 0, cycle: cycle, expert: expert)
      sequence += 1
      events << event(sequence, 'route_end', route: cycle + 1, request: 'r1',
                      block: 0, cycle: cycle, demand_count: 1)
      sequence += 1
    end
    rows = [{ 'type' => 'begin', 'version' => 1, 'limit_bytes' => 1_048_576 }]
    rows.first['pid'] = pid unless pid.nil?
    rows.concat(events)
    rows << { 'type' => 'end', 'events' => events.length, 'dropped' => 0, 'truncated' => false }
    File.open(path, 'w') { |file| rows.each { |row| file.puts(JSON.generate(row)) } }
    path
  end

  def event(sequence, kind, **fields)
    { 'type' => 'event', 'sequence' => sequence, 'kind' => kind }.merge(fields.transform_keys(&:to_s))
  end

  def test_exact_arena_and_replay_demand_are_joined_without_claiming_live_acceptance
    Dir.mktmpdir do |dir|
      trace = write_trace(File.join(dir, 'slot.jsonl'))
      result = IQ3ProfileSweep.run(slot_trace: trace, layout_inputs: LAYOUT_INPUTS,
                                   l2_slots: [0, 1], rate_gbps: 5.0,
                                   trace_output_tokens: 128)
      assert_equal 'exploratory_projection', result.fetch(:classification)
      assert_equal 'none', result.fetch(:predictor_mode)
      zero, one = result.fetch(:profiles)
      assert_operator one.fetch(:exact_arena_bytes), :>, zero.fetch(:exact_arena_bytes)
      assert_equal 62 * IQ3ProfileSweep::PROXY_SLOT_BYTES,
                   zero.fetch(:replay).fetch(:demand_bytes_proxy)
      assert_equal 61 * IQ3ProfileSweep::PROXY_SLOT_BYTES,
                   one.fetch(:replay).fetch(:demand_bytes_proxy)
      assert_equal 1, one.fetch(:replay).fetch(:l2_hits)
      assert_equal true, one.fetch(:projection_meets_42)
      assert_equal true, one.fetch(:projection_meets_47)
      assert_match(/measured physical I\/O/, result.fetch(:limitations).join(' '))
    end
  end

  def test_exact_target_profiles_and_capacity_monotonicity
    Dir.mktmpdir do |dir|
      trace = write_trace(File.join(dir, 'slot.jsonl'))
      capacities = [0, 1, 10, 3400, 3500, 3584]
      result = IQ3ProfileSweep.run(slot_trace: trace, layout_inputs: LAYOUT_INPUTS,
                                   l2_slots: capacities, trace_output_tokens: 62)
      profiles = result.fetch(:profiles)
      expected = {
        3400 => [13_187_235_840, 19_816_944_008],
        3500 => [13_396_606_976, 20_026_315_144],
        3584 => [13_573_210_112, 20_202_918_280]
      }
      expected.each do |slots, (arena_bytes, footprint_bytes)|
        profile = profiles.find { |item| item.fetch(:l2_slots) == slots }
        assert_equal arena_bytes, profile.fetch(:exact_arena_bytes)
        assert_equal footprint_bytes,
                     profile.fetch(:projected_phys_footprint_after_prefill_release_bytes)
      end
      assert profiles.each_cons(2).all? { |left, right| left.fetch(:exact_arena_bytes) < right.fetch(:exact_arena_bytes) }
      assert profiles.each_cons(2).all? do |left, right|
        left.fetch(:replay).fetch(:demand_bytes_proxy) >= right.fetch(:replay).fetch(:demand_bytes_proxy)
      end
    end
  end

  def test_demand_is_normalized_to_128_outputs_but_raw_proxy_is_preserved
    Dir.mktmpdir do |dir|
      trace = write_trace(File.join(dir, 'slot.jsonl'))
      result = IQ3ProfileSweep.run(slot_trace: trace, layout_inputs: LAYOUT_INPUTS,
                                   l2_slots: [0], trace_output_tokens: 64)
      replay = result.fetch(:profiles).first.fetch(:replay)
      assert_equal 62 * IQ3ProfileSweep::PROXY_SLOT_BYTES,
                   replay.fetch(:raw_demand_bytes_proxy)
      assert_equal 2 * replay.fetch(:raw_demand_bytes_proxy),
                   replay.fetch(:demand_bytes_proxy)
    end
  end

  def test_synthetic_prediction_is_explicitly_exploratory
    Dir.mktmpdir do |dir|
      trace = write_trace(File.join(dir, 'slot.jsonl'))
      result = IQ3ProfileSweep.run(slot_trace: trace, layout_inputs: LAYOUT_INPUTS,
                                   l2_slots: [0], coverage: 0.0, precision: 1.0)
      assert_equal 'exploratory_projection', result.fetch(:classification)
      assert_equal 'synthetic_coverage_precision', result.fetch(:predictor_mode)
      assert_equal 'synthetic_coverage_precision',
                   result.fetch(:profiles).first.fetch(:replay).fetch(:prediction_mode)
      assert_nil result.dig(:profiles, 0, :projected_tok_s_at_rate_with_42_overhead)
    end
  end

  def test_actual_predictor_pair_rejects_different_or_missing_process_ids
    Dir.mktmpdir do |dir|
      slot = write_trace(File.join(dir, 'slot.jsonl'), pid: 12)
      moe = File.join(dir, 'moe.jsonl')
      rows = [
        { 'type' => 'begin', 'version' => 1, 'pid' => 13, 'limit_bytes' => 1024 },
        { 'type' => 'routes', 'request' => 'r1' },
        { 'type' => 'end', 'routes' => 1, 'dropped' => 0, 'truncated' => false }
      ]
      File.open(moe, 'w') { |file| rows.each { |row| file.puts(JSON.generate(row)) } }
      error = assert_raises(IQ3TraceValidate::InvalidTrace) do
        IQ3ProfileSweep.run(slot_trace: slot, layout_inputs: LAYOUT_INPUTS,
                            l2_slots: [0], moe_routes: moe)
      end
      assert_match(/process IDs differ/, error.message)
    end
  end

  def test_invalid_profile_lists_and_bad_layout_json_fail_closed
    Dir.mktmpdir do |dir|
      trace = write_trace(File.join(dir, 'slot.jsonl'))
      [[], [0, 0], [-1], Array.new(IQ3ProfileSweep::MAX_PROFILES + 1, 0)].each do |capacities|
        error = assert_raises(IQ3ProfileSweep::SweepError) do
          IQ3ProfileSweep.run(slot_trace: trace, layout_inputs: LAYOUT_INPUTS, l2_slots: capacities)
        end
        assert_match(/l2_slots/, error.message)
      end

      bad_layout = File.join(dir, 'layout.json')
      File.write(bad_layout, '{')
      error = assert_raises(IQ3ProfileSweep::SweepError) do
        IQ3ProfileSweep.run(slot_trace: trace, layout_inputs: bad_layout, l2_slots: [0])
      end
      assert_match(/unexpected token/, error.message)

      inconsistent_layout = File.join(dir, 'inconsistent-layout.json')
      layout = JSON.parse(File.read(LAYOUT_INPUTS))
      layout.fetch('geometry')['current_arena_bytes_from_status'] += 1
      File.write(inconsistent_layout, JSON.generate(layout))
      error = assert_raises(IQ3ProfileSweep::SweepError) do
        IQ3ProfileSweep.run(slot_trace: trace, layout_inputs: inconsistent_layout, l2_slots: [0])
      end
      assert_match(/current arena mismatch/, error.message)
    end
  end

  def test_cli_accepts_a_capacity_list_and_labels_projection
    Dir.mktmpdir do |dir|
      trace = write_trace(File.join(dir, 'slot.jsonl'))
      stdout, stderr, status = Open3.capture3(RbConfig.ruby, TOOL, trace,
                                               '--layout-inputs', LAYOUT_INPUTS,
                                               '--l2-slots', '0,1', '--rate-gbps', '5')
      assert status.success?, "CLI failed: #{stderr}"
      result = JSON.parse(stdout)
      assert_equal 'exploratory_projection', result.fetch('classification')
      assert_equal [0, 1], result.fetch('profiles').map { |profile| profile.fetch('l2_slots') }
    end
  end
end
