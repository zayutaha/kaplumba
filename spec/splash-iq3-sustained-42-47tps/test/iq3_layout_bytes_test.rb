# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require_relative '../tools/iq3_layout_bytes'

SPEC_DIR = File.expand_path('..', __dir__)
TOOL = File.join(SPEC_DIR, 'tools', 'iq3_layout_bytes.rb')

class Iq3LayoutBytesTest < Minitest::Test
  def report
    stdout, stderr, status = Open3.capture3(RbConfig.ruby, TOOL)
    assert status.success?, "layout calculator failed: #{stderr}"
    JSON.parse(stdout)
  end

  def test_current_layouts_reproduce_status_arena_bytes
    result = report
    assert_equal 8_669_642_752, result.fetch('current_arena_bytes')
    assert_equal 6_047_514_624, result.fetch('l1_arena_bytes_at_60_per_block')
    assert_equal 48, result.fetch('layouts').sum { |layout| layout.fetch('blocks') }
  end

  def test_uniform_by_block_l2_profiles_use_exact_per_layout_arena_sizes
    profiles = report.fetch('profiles')
    expected = {
      3400 => [13_187_235_840, [71, 638, 71, 992, 212, 1062, 354]],
      3500 => [13_396_606_976, [73, 656, 73, 1021, 219, 1094, 364]],
      3584 => [13_573_210_112, [75, 672, 75, 1045, 224, 1120, 373]]
    }
    profiles.each do |profile|
      bytes, distribution = expected.fetch(profile.fetch('l2_slots'))
      assert_equal bytes, profile.fetch('arena_bytes')
      assert_equal distribution, profile.fetch('l2_slots_by_layout')
      assert_equal profile.fetch('l2_slots'), distribution.sum
    end
  end

  def test_exact_arena_projection_reconciles_to_matched_footprint_inputs
    profiles = report.fetch('profiles').to_h { |profile| [profile.fetch('l2_slots'), profile] }
    expected = {
      3400 => [19_816_944_008, 20_016_944_008, 1_226_462_088],
      3500 => [20_026_315_144, 20_226_315_144, 1_435_833_224],
      3584 => [20_202_918_280, 20_402_918_280, 1_612_436_360]
    }
    expected.each do |slots, (after_prefill, max_context, os_excess)|
      profile = profiles.fetch(slots)
      assert_equal after_prefill, profile.fetch('projected_phys_footprint_after_prefill_release_bytes')
      assert_equal max_context, profile.fetch('projected_phys_footprint_at_max_context_bytes')
      assert_equal os_excess, profile.fetch('excess_over_os_cap_at_max_context_bytes')
    end
  end

  def test_public_profile_api_matches_the_recorded_exact_profiles
    data = JSON.parse(File.read(File.expand_path('../evidence/t0.3-memory/layout-inputs.json', __dir__)))
    calculator = IQ3LayoutBytes::Calculator.new(data)
    expected = {
      3400 => [13_187_235_840, [71, 638, 71, 992, 212, 1062, 354]],
      3500 => [13_396_606_976, [73, 656, 73, 1021, 219, 1094, 364]],
      3584 => [13_573_210_112, [75, 672, 75, 1045, 224, 1120, 373]]
    }
    expected.each do |slots, (bytes, distribution)|
      result = calculator.profile(slots)
      assert_equal bytes, result.fetch('arena_bytes')
      assert_equal distribution, result.fetch('l2_slots_by_layout')
    end
  end

  def test_public_profile_api_rejects_invalid_capacity
    data = JSON.parse(File.read(File.expand_path('../evidence/t0.3-memory/layout-inputs.json', __dir__)))
    calculator = IQ3LayoutBytes::Calculator.new(data)
    [-1, 0xffff_ffff, 3.5, '3400'].each do |slots|
      error = assert_raises(ArgumentError) { calculator.profile(slots) }
      assert_match(/l2_slots/, error.message)
    end
  end
end
