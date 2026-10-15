use kaplumba_engine::sampler::{
    AdvancedSamplerConfig, Sampler, SamplerConfig, SamplerError, min_p_filter, nucleus_filter,
    penalize_logits,
};

#[test]
fn repetition_penalty_handles_sign_zero_and_duplicate_membership() {
    let adjusted = penalize_logits(&[2.0, -2.0, 0.0, 4.0], &[0, 1, 1, 2], 2.0).unwrap();
    assert_eq!(adjusted, vec![1.0, -4.0, 0.0, 4.0]);
}

#[test]
fn repetition_penalty_rejects_invalid_values_and_out_of_range_history() {
    assert_eq!(
        penalize_logits(&[1.0], &[], f32::NAN),
        Err(SamplerError::InvalidRepetitionPenalty)
    );
    assert_eq!(
        penalize_logits(&[1.0], &[1], 1.5),
        Err(SamplerError::InvalidHistoryToken { id: 1, vocab: 1 })
    );
    assert_eq!(
        AdvancedSamplerConfig {
            min_p: f32::INFINITY,
            repetition_penalty: 1.0,
        }
        .validate(),
        Err(SamplerError::InvalidMinP)
    );
    for repetition_penalty in [f32::NAN, 0.99, 2.01] {
        assert_eq!(
            AdvancedSamplerConfig {
                min_p: 0.0,
                repetition_penalty,
            }
            .validate(),
            Err(SamplerError::InvalidRepetitionPenalty)
        );
    }
}

#[test]
fn invalid_policy_update_is_atomic() {
    let mut sampler = Sampler::new(SamplerConfig::default(), 123).unwrap();
    let before = sampler.advanced_config();
    let state = sampler.state();
    assert_eq!(
        sampler.set_advanced_config(AdvancedSamplerConfig {
            min_p: 0.0,
            repetition_penalty: 3.0,
        }),
        Err(SamplerError::InvalidRepetitionPenalty)
    );
    assert_eq!(sampler.advanced_config(), before);
    assert_eq!(sampler.state(), state);
}

#[test]
fn min_p_keeps_equality_and_maximum_at_endpoints() {
    let weights = [(0, 1.0), (1, 0.5), (2, 0.499)];
    assert_eq!(
        min_p_filter(&weights, 0.5).unwrap(),
        vec![(0, 1.0), (1, 0.5)]
    );
    assert_eq!(min_p_filter(&weights, 0.0).unwrap(), weights);
    assert_eq!(min_p_filter(&weights, 1.0).unwrap(), vec![(0, 1.0)]);
    assert_eq!(
        min_p_filter(&[(0, 1.0), (1, 1.0)], 1.0).unwrap(),
        vec![(0, 1.0), (1, 1.0)]
    );
}

#[test]
fn top_p_keeps_the_crossing_candidate_after_min_p() {
    let min_p = min_p_filter(&[(2, 0.5), (1, 0.5), (0, 0.1)], 0.21).unwrap();
    assert_eq!(min_p, vec![(2, 0.5), (1, 0.5)]);
    assert_eq!(nucleus_filter(&min_p, 0.5).unwrap(), vec![(2, 0.5)]);
    assert_eq!(nucleus_filter(&min_p, 0.75).unwrap(), min_p);
}

#[test]
fn greedy_penalty_precedes_argmax_and_does_not_advance_rng() {
    let mut sampler = Sampler::new_with_advanced(
        SamplerConfig {
            temperature: 0.0,
            top_k: 2,
            top_p: 1.0,
        },
        AdvancedSamplerConfig {
            min_p: 1.0,
            repetition_penalty: 2.0,
        },
        5,
    )
    .unwrap();
    let state = sampler.state();
    assert_eq!(sampler.sample_with_history(&[4.0, 3.0], &[0]).unwrap(), 1);
    assert_eq!(sampler.state(), state);
    let generated_prefix = sampler.sample_with_history(&[4.0, 3.0], &[]).unwrap();
    assert_eq!(generated_prefix, 0);
    assert_eq!(
        sampler
            .sample_with_history(&[4.0, 3.0], &[generated_prefix])
            .unwrap(),
        1
    );
    assert_eq!(sampler.state(), state, "greedy bypasses the random draw");
}

#[test]
fn advanced_sampling_is_seeded_and_neutral_sampling_matches_legacy() {
    let base = SamplerConfig {
        temperature: 0.8,
        top_k: 4,
        top_p: 0.9,
    };
    let policy = AdvancedSamplerConfig {
        min_p: 0.1,
        repetition_penalty: 1.3,
    };
    let logits = [2.0, 1.0, 0.5, -0.5, -1.0];
    let mut left = Sampler::new_with_advanced(base, policy, 99).unwrap();
    let mut right = Sampler::new_with_advanced(base, policy, 99).unwrap();
    for _ in 0..128 {
        assert_eq!(
            left.sample_with_history(&logits, &[0, 2, 2]).unwrap(),
            right.sample_with_history(&logits, &[0, 2]).unwrap()
        );
    }

    let neutral = AdvancedSamplerConfig::default();
    let mut legacy = Sampler::new(base, 17).unwrap();
    let mut reference = Sampler::new_with_advanced(base, neutral, 17).unwrap();
    for _ in 0..128 {
        assert_eq!(
            legacy.sample(&logits).unwrap(),
            reference.sample_with_history(&logits, &[0, 2]).unwrap()
        );
    }
}
