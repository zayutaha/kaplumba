# frozen_string_literal: true

# Exact finite-state checks for variable-width speculative decoding. This is a
# research oracle, not production sampling code.
module IQ3VerifyStoppingAnalysis
  module_function

  DFLASH_SLOPE = 0.7
  DFLASH_INTERCEPTS = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0].freeze
  SEED_KNOTS = [1, 2, 4, 8].freeze
  SEED_COSTS = [0.60, 0.69, 0.85, 1.0].freeze
  CANDIDATE_COUNT = 16
  CONFIDENCE_MIN = 1.0 / CANDIDATE_COUNT

  PROFILE = {
    confidence0: 0.11741774487820511,
    confidence1: 0.31580954873382344,
    high: [0.8505608397095354, 0.811747960716109, 0.9381947090532063,
           0.7039154105405007, 0.897170956033643].freeze,
    low: [0.14135681607772285, 0.5214204984841093, 0.1328036056232999,
          0.16115349272175872, 0.7272048954772754].freeze
  }.freeze

  class Error < StandardError; end

  # One-lane row count from draft_verify_rows using the initial DFlash prior
  # and VerifyBudget's one-lane seed costs.
  def selected_rows(confidences, slope: DFLASH_SLOPE, intercepts: DFLASH_INTERCEPTS,
                    costs: nil)
    raise Error, 'expected seven proposal confidences' unless confidences.length == 7
    raise Error, 'expected seven acceptance intercepts' unless intercepts.length == 7

    cost = costs || Array.new(9) { |rows| seed_cost(rows) }
    unless (1..8).all? { |rows| cost[rows].finite? && cost[rows].positive? }
      raise Error, 'row costs must be finite and positive for rows 1..8'
    end

    survival = 1.0
    expected = 1.0
    best = expected / cost[1]
    taken = 0
    confidences.each_with_index do |confidence, position|
      raise Error, 'confidence must be finite' unless confidence.finite?

      q = [[confidence, 1.0e-6].max, 1.0 - 1.0e-6].min
      z = slope * Math.log(q / (1.0 - q)) + intercepts[position]
      survival *= 1.0 / (1.0 + Math.exp(-z))
      expected += survival
      value = expected / cost[position + 2]
      if value > best
        best = value
        taken = position + 1
      end
    end
    taken + 1
  end

  def seed_cost(rows)
    return 0.0 unless (1..8).cover?(rows)

    upper = 1
    upper += 1 while upper < 3 && rows > SEED_KNOTS[upper]
    t = (rows - SEED_KNOTS[upper - 1]).to_f /
        (SEED_KNOTS[upper] - SEED_KNOTS[upper - 1])
    SEED_COSTS[upper - 1] + t * (SEED_COSTS[upper] - SEED_COSTS[upper - 1])
  end

  # Probability the selected candidate is rank A (rank zero). The other 15
  # candidates share residual mass, matching confidence = max(q) = 1/mass.
  def probability_a(confidence, top_a:)
    raise Error, 'confidence outside a 16-candidate softmax range' unless
      confidence.finite? && confidence >= CONFIDENCE_MIN && confidence <= 1.0

    top_a ? confidence : (1.0 - confidence) / (CANDIDATE_COUNT - 1)
  end

  # Gives the exact second-output probability when target and proposal are
  # identical at each prefix, so every proposal passes p/q acceptance.
  def source_faithful_profile
    paths = [{ states: [], confidences: [], probability: 1.0 }]
    7.times do |position|
      paths = paths.flat_map do |path|
        confidence, top_a = profile_condition(position, path[:states])
        pa = probability_a(confidence, top_a: top_a)
        [[0, pa], [1, 1.0 - pa]].map do |state, branch_probability|
          {
            states: path[:states] + [state],
            confidences: path[:confidences] + [confidence],
            probability: path[:probability] * branch_probability
          }
        end
      end
    end

    target_a = PROFILE[:confidence1]
    row_probabilities = Hash.new(0.0)
    auto_a = 0.0
    prefix_a = 0.0
    future_a = 0.0
    fixed_two_a = 0.0
    fixed_six_a = 0.0
    paths.each do |path|
      states = path[:states]
      rows = selected_rows(path[:confidences])
      row_probabilities[rows] += path[:probability]

      # With fixed width 2 the first proposal is verified and a target bonus
      # is drawn at position 1. With any width >=3, proposal 1 is emitted.
      auto_a += path[:probability] * second_a(rows, states, target_a)
      prefix_rows = states[0].zero? ? 2 : 6
      prefix_a += path[:probability] * second_a(prefix_rows, states, target_a)
      future_rows = states[1].zero? ? 6 : 2
      future_a += path[:probability] * second_a(future_rows, states, target_a)
      fixed_two_a += path[:probability] * second_a(2, states, target_a)
      fixed_six_a += path[:probability] * second_a(6, states, target_a)
    end

    total = paths.sum { |path| path[:probability] }
    raise Error, "path probability mass is #{total}" unless (total - 1.0).abs < 1.0e-12

    {
      target_second_a: target_a,
      auto_second_a: auto_a,
      prefix_stopping_second_a: prefix_a,
      future_conditioned_second_a: future_a,
      fixed_two_second_a: fixed_two_a,
      fixed_six_second_a: fixed_six_a,
      row_probabilities: row_probabilities.sort.to_h,
      probability_rows_at_least_3: row_probabilities.sum { |rows, p| rows >= 3 ? p : 0.0 },
      path_probability: total
    }
  end

  # p=q A/B filter: verify proposal A; if the proposal is B, discard it and
  # draw directly from target. This intentionally non-stopping filter is the
  # compact 3/4-bias control recorded in the research note.
  def naive_ab_filter_probability_a(target_a: 0.5, proposal_a: 0.5)
    proposal_a + (1.0 - proposal_a) * target_a
  end

  def profile_condition(position, states)
    if position.zero?
      [PROFILE[:confidence0], true]
    elsif position == 1
      [PROFILE[:confidence1], true]
    else
      previous = states.fetch(position - 1)
      [PROFILE.fetch(previous.zero? ? :high : :low).fetch(position - 2), previous.zero?]
    end
  end
  private_class_method :profile_condition

  def second_a(rows, states, target_a)
    raise Error, 'profile selected fewer than two rows' if rows < 2

    rows >= 3 ? (states[1].zero? ? 1.0 : 0.0) : target_a
  end
  private_class_method :second_a
end
