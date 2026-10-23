use kaplumba_engine::qwen38::speculative::{
    SpeculativeOutcome, SpeculativeSamplingError, accept_or_correct,
};

#[test]
fn accepts_proposals_at_the_p_over_q_threshold() {
    let target = [(0, 0.8), (1, 0.2)];
    let proposal = [(0, 0.5), (1, 0.5)];
    assert_eq!(
        accept_or_correct(&target, &proposal, 0, 0.999, 0.0).unwrap(),
        SpeculativeOutcome::Accepted(0)
    );
    assert_eq!(
        accept_or_correct(&target, &proposal, 1, 0.399, 0.0).unwrap(),
        SpeculativeOutcome::Accepted(1)
    );
    assert_eq!(
        accept_or_correct(&target, &proposal, 1, 0.4, 0.0).unwrap(),
        SpeculativeOutcome::Corrected(0)
    );
}

#[test]
fn rejection_draws_from_positive_target_minus_proposal_mass() {
    let target = [(10, 0.8), (20, 0.2)];
    let proposal = [(10, 0.5), (20, 0.5)];
    assert_eq!(
        accept_or_correct(&target, &proposal, 20, 0.7, 0.0).unwrap(),
        SpeculativeOutcome::Corrected(10)
    );

    let target = [(10, 0.25), (20, 0.75)];
    let proposal = [(10, 0.75), (20, 0.25)];
    assert_eq!(
        accept_or_correct(&target, &proposal, 10, 0.5, 0.0).unwrap(),
        SpeculativeOutcome::Corrected(20)
    );
}

#[test]
fn identical_and_greedy_point_mass_distributions_are_exact() {
    let sampled = [(3, 0.7), (8, 0.3)];
    assert_eq!(
        accept_or_correct(&sampled, &sampled, 8, 0.999, 0.0).unwrap(),
        SpeculativeOutcome::Accepted(8)
    );

    let greedy_target = [(4, 1.0)];
    let greedy_proposal = [(9, 1.0)];
    assert_eq!(
        accept_or_correct(&greedy_target, &greedy_proposal, 9, 0.5, 0.5).unwrap(),
        SpeculativeOutcome::Corrected(4)
    );
}

#[test]
fn rejects_invalid_probability_rows_and_draws() {
    let valid = [(0, 1.0)];
    assert_eq!(
        accept_or_correct(&[], &valid, 0, 0.0, 0.0),
        Err(SpeculativeSamplingError::EmptyDistribution)
    );
    assert_eq!(
        accept_or_correct(&[(0, f32::NAN)], &valid, 0, 0.0, 0.0),
        Err(SpeculativeSamplingError::InvalidProbability)
    );
    assert_eq!(
        accept_or_correct(&[(0, 0.5), (0, 0.5)], &valid, 0, 0.0, 0.0),
        Err(SpeculativeSamplingError::DuplicateToken)
    );
    assert_eq!(
        accept_or_correct(&[(0, 0.5)], &valid, 0, 0.0, 0.0),
        Err(SpeculativeSamplingError::NonNormalized)
    );
    assert_eq!(
        accept_or_correct(&valid, &valid, 0, 1.0, 0.0),
        Err(SpeculativeSamplingError::InvalidDraw)
    );
    assert_eq!(
        accept_or_correct(&valid, &valid, 0, 0.0, f32::INFINITY),
        Err(SpeculativeSamplingError::InvalidDraw)
    );
    assert_eq!(
        accept_or_correct(&valid, &valid, 1, 0.0, 0.0),
        Err(SpeculativeSamplingError::ZeroProposalProbability)
    );
    assert_eq!(
        accept_or_correct(
            &[(0, 0.5), (1, 0.5)],
            &[(0, 0.500005), (1, 0.5)],
            0,
            0.99999,
            0.0,
        ),
        Err(SpeculativeSamplingError::EmptyResidual)
    );
}
