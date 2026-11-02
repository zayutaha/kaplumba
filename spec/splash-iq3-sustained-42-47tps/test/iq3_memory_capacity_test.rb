# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'tmpdir'
require_relative '../tools/iq3_memory_capacity'

class IQ3MemoryCapacityTest < Minitest::Test
  SPEC_DIR = File.expand_path('..', __dir__)
  TOOL = File.join(SPEC_DIR, 'tools', 'iq3_memory_capacity.rb')
  INPUTS = File.join(SPEC_DIR, 'evidence/t0.3-memory/layout-inputs.json')

  def test_default_projection_finds_exact_largest_capacity_and_boundary
    result = IQ3MemoryCapacity.solve(layout_inputs: INPUTS)

    assert_equal true, result.fetch(:feasible_profile_exists)
    assert_equal 1_869, result.fetch(:maximum_l2_slots)
    assert_equal ['os_cap'], result.fetch(:limiting_cap_at_next_capacity)
    profile = result.fetch(:maximum_profile)
    assert_equal 9_971_449_856, profile.fetch(:exact_arena_bytes)
    assert_equal 18_589_323_656, profile.fetch(:projected_decode_footprint_bytes)
    assert_equal 18_789_323_656, profile.fetch(:projected_max_context_footprint_bytes)
    assert_equal 160_676_344, profile.fetch(:decode_cap_slack_bytes)
    assert_equal 1_158_264, profile.fetch(:os_cap_slack_bytes)

    next_profile = result.fetch(:next_capacity_profile)
    assert_equal 1_870, next_profile.fetch(:l2_slots)
    assert_equal(-1_430_408, next_profile.fetch(:os_cap_slack_bytes))
    assert_equal true, next_profile.fetch(:fits_decode_cap)
    assert_equal false, next_profile.fetch(:fits_os_cap)
  end

  def test_measured_baseline_and_unverified_context_estimate_are_distinguished
    result = IQ3MemoryCapacity.solve(layout_inputs: INPUTS)
    assumptions = result.fetch(:assumptions)
    assert_equal 17_287_516_552, assumptions.fetch(:measured_baseline_phys_footprint_bytes)
    assert_match(/not a measured 8k/, assumptions.fetch(:measured_baseline_profile))
    assert_equal 200_000_000, assumptions.fetch(:max_context_growth_bytes)
    assert_match(/unverified estimate/, assumptions.fetch(:max_context_growth_status))
    assert_equal 0, assumptions.fetch(:assumed_prefill_release_bytes)
    assert_equal 0, assumptions.fetch(:assumed_other_physical_reclaim_bytes)
    assert_match(/0 B safe physical reclaim/, assumptions.fetch(:physical_reclaim_status))

    inventory = result.fetch(:reclaim_inventory)
    assert_equal 805_306_368, inventory.select { |item| item.fetch(:name).include?('reserve') }
                                            .sum { |item| item.fetch(:bytes) }
    assert inventory.all? { |item| item.fetch(:usable_as_proven_reclaim_bytes).zero? }
  end

  def test_assumed_prefill_release_is_explicit_and_bounded
    scratch_bytes = 1_988_165_632
    result = IQ3MemoryCapacity.solve(layout_inputs: INPUTS,
                                     assumed_prefill_release_bytes: scratch_bytes)
    assert_equal 2_816, result.fetch(:maximum_l2_slots)
    assert_equal scratch_bytes,
                 result.fetch(:assumptions).fetch(:assumed_prefill_release_bytes)
    assert_match(/scenario assumption/, result.fetch(:assumptions).fetch(:prefill_release_status))
    assert_equal ['os_cap'], result.fetch(:limiting_cap_at_next_capacity)
  end

  def test_exact_budget_boundary_is_inclusive_for_both_caps
    baseline = IQ3MemoryCapacity.solve(layout_inputs: INPUTS)
    profile = baseline.fetch(:maximum_profile)
    result = IQ3MemoryCapacity.solve(
      layout_inputs: INPUTS,
      os_cap_bytes: profile.fetch(:projected_max_context_footprint_bytes),
      decode_cap_bytes: profile.fetch(:projected_decode_footprint_bytes)
    )
    assert_equal profile.fetch(:l2_slots), result.fetch(:maximum_l2_slots)
    assert_equal true, result.fetch(:maximum_profile).fetch(:fits_os_cap)
    assert_equal true, result.fetch(:maximum_profile).fetch(:fits_decode_cap)
    assert_equal ['decode_cap', 'os_cap'], result.fetch(:limiting_cap_at_next_capacity)
  end

  def test_infeasible_minimum_profile_is_reported_without_inventing_capacity
    result = IQ3MemoryCapacity.solve(layout_inputs: INPUTS, os_cap_bytes: 1, decode_cap_bytes: 1)
    assert_equal false, result.fetch(:feasible_profile_exists)
    assert_nil result.fetch(:maximum_l2_slots)
    minimum = result.fetch(:minimum_profile_if_infeasible)
    assert_equal 0, minimum.fetch(:l2_slots)
    assert_operator minimum.fetch(:os_cap_slack_bytes), :<, 0
    assert_equal ['decode_cap', 'os_cap'], result.fetch(:limiting_cap_at_next_capacity)
  end

  def test_negative_or_impossible_budget_inputs_are_rejected
    invalid = [
      { max_context_growth_bytes: -1 },
      { assumed_prefill_release_bytes: -1 },
      { assumed_physical_reclaim_bytes: -1 },
      { os_cap_bytes: 0 },
      { decode_cap_bytes: -1 },
      { assumed_prefill_release_bytes: 1_988_165_633 },
      { assumed_prefill_release_bytes: 1_988_165_632,
        assumed_physical_reclaim_bytes: 17_287_516_552 }
    ]
    invalid.each do |options|
      error = assert_raises(IQ3MemoryCapacity::CapacityError) do
        IQ3MemoryCapacity.solve(layout_inputs: INPUTS, **options)
      end
      refute_empty error.message
    end
  end

  def test_expert_universe_is_the_upper_boundary
    result = IQ3MemoryCapacity.solve(layout_inputs: INPUTS,
                                     os_cap_bytes: 100_000_000_000,
                                     decode_cap_bytes: 100_000_000_000,
                                     max_context_growth_bytes: 0)
    assert_equal 21_696, result.fetch(:maximum_l2_slots)
    assert_equal 'expert_universe', result.fetch(:limiting_cap_at_next_capacity)
    assert_nil result.fetch(:next_capacity_profile)
  end

  def test_cli_emits_json_projection_and_supports_explicit_scenario
    stdout, stderr, status = Open3.capture3(
      RbConfig.ruby, TOOL, '--assume-prefill-release-bytes', '1988165632'
    )
    assert status.success?, "CLI failed: #{stderr}"
    result = JSON.parse(stdout)
    assert_equal 'memory_projection_only_live_profile_not_approved', result.fetch('classification')
    assert_equal 2_816, result.fetch('maximum_l2_slots')
    assert_match(/not measured or implemented/,
                 result.fetch('assumptions').fetch('prefill_release_status'))
  end
end
