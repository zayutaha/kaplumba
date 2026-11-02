# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'

SPEC_DIR = File.expand_path('..', __dir__)
REPO_DIR = File.expand_path('../../..', __dir__)
TOOLS_DIR = File.join(SPEC_DIR, 'tools')
EVIDENCE_DIR = File.join(SPEC_DIR, 'evidence', 't0.1-parent')
TRACE_PATH = File.join(
  REPO_DIR,
  'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz'
)

class ReplayToolsTest < Minitest::Test
  def run_json(script, *args, env: {})
    stdout, stderr, status = Open3.capture3(
      env,
      RbConfig.ruby,
      File.join(TOOLS_DIR, script),
      *args
    )
    assert status.success?, "#{script} failed: #{stderr}"
    JSON.parse(stdout)
  end

  def read_json(name)
    JSON.parse(File.read(File.join(EVIDENCE_DIR, name)))
  end

  def read_jsonl(name)
    File.readlines(File.join(EVIDENCE_DIR, name), chomp: true).map do |line|
      JSON.parse(line)
    end
  end

  def test_two_tier_replay_matches_recorded_results
    actual = run_json('two_tier_cache.rb', TRACE_PATH)
    expected = read_json('two-tier-hard50.json')
    assert_equal expected, actual
  end

  def test_synthetic_lookahead_reproduces_3584_t4_bound
    actual = run_json(
      'lookahead_cache.rb', TRACE_PATH, '1', '60', '3584', '0.615', '0.5475', '42',
      env: { 'L1_PROTECT' => '0', 'L2_PROTECT' => '1' }
    )
    expected = read_jsonl('lookahead-47-results.jsonl').find do |row|
      row['c1'] == 60 && row['c2'] == 3584 &&
        row['coverage'] == 0.615 && row['precision'] == 0.5475
    end
    refute_nil expected, 'recorded 60/3,584 T4-bound row missing'
    assert_equal expected, actual
    assert_equal 6_345, actual['ssd_demand_misses']
    assert_equal 13_324_500_000, actual['ssd_bytes']
  end

  def test_spatial_locality_reproduces_recorded_read_amplification
    actual = run_json('spatial_locality.rb', TRACE_PATH)
    expected = read_json('spatial-locality.json')
    assert_equal expected, actual
    assert_in_delta 4.098148553101538, actual.dig('dense_window_5', 'amplification'), 1e-12
    assert_equal 497_420_697_600, actual.dig('dense_window_5', 'read_bytes')
  end

  def test_victim_cache_replays_recorded_misses_and_bytes
    expected_rows = read_jsonl('victim-cache-results.jsonl')
    [[0, false], [1024, false], [1024, true], [3072, false]].each do |capacity, reset|
      args = [TRACE_PATH, '1', capacity.to_s]
      args << 'reset' if reset
      actual = run_json('victim_cache.rb', *args)
      expected = expected_rows.find do |row|
        row['cap_slots'] == capacity && row['reset_at_decode'] == reset
      end
      refute_nil expected, "missing victim-cache receipt for #{capacity}/#{reset}"
      assert_equal expected, actual
    end
  end

  def test_extent_harness_preserves_parent_receipt_and_compiles
    parent = File.join(
      REPO_DIR,
      'spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x2-extent-bandwidth-20261102/iq3-extent-bandwidth.c'
    )
    copy = File.join(TOOLS_DIR, 'iq3_extent_bandwidth.c')
    assert File.file?(parent), 'parent extent benchmark evidence is missing'
    _stdout, stderr, status = Open3.capture3(
      'cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-pthread', '-fsyntax-only', copy
    )
    assert status.success?, "extent harness compile failed: #{stderr}"
  end
end
