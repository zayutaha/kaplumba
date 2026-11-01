# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../tools/iq3_verify_stopping_analysis'

class IQ3VerifyStoppingAnalysisTest < Minitest::Test
  Analysis = IQ3VerifyStoppingAnalysis

  def test_seed_costs_match_the_runtime_one_lane_interpolation
    assert_equal [0.60, 0.69, 0.77, 0.85, 0.8875, 0.925, 0.9625, 1.0],
                 (1..8).map { |rows| Analysis.seed_cost(rows) }
  end

  def test_fixed_widths_preserve_target_marginal_when_target_equals_draft
    result = Analysis.source_faithful_profile

    assert_in_delta result[:target_second_a], result[:fixed_two_second_a], 1.0e-12
    assert_in_delta result[:target_second_a], result[:fixed_six_second_a], 1.0e-12
  end

  def test_decision_from_committed_prefix_preserves_target_marginal
    result = Analysis.source_faithful_profile

    assert_in_delta result[:target_second_a], result[:prefix_stopping_second_a], 1.0e-12
  end

  def test_source_faithful_auto_selector_changes_target_marginal
    result = Analysis.source_faithful_profile

    assert_in_delta 1.0, result[:path_probability], 1.0e-12
    assert_equal({ 2 => 0.7313847650406695,
                   5 => 0.05056736576381545,
                   6 => 0.21804786919551483 }, result[:row_probabilities])
    assert_in_delta 0.31580954873382344, result[:target_second_a], 1.0e-12
    assert_in_delta 0.49959352755761804, result[:auto_second_a], 1.0e-12
    refute_in_delta result[:target_second_a], result[:auto_second_a], 1.0e-6
  end

  def test_future_proposal_conditioned_width_shows_sampling_bias
    result = Analysis.source_faithful_profile

    assert_in_delta 0.5318834263961858, result[:future_conditioned_second_a], 1.0e-12
    refute_in_delta result[:target_second_a], result[:future_conditioned_second_a], 1.0e-6
  end

  def test_naive_p_equals_q_ab_filter_reproduces_three_quarters
    assert_equal 0.75, Analysis.naive_ab_filter_probability_a
  end

  def test_rejects_confidences_outside_sixteen_candidate_softmax_range
    error = assert_raises(Analysis::Error) do
      Analysis.probability_a(0.01, top_a: true)
    end
    assert_match(/16-candidate softmax range/, error.message)
  end
end
