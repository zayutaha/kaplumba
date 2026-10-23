use kaplumba_engine::qwen38::sampling::{
    QwenSampler, QwenSamplingConfig, QwenSamplingError, apply_presence_penalty,
};
use kaplumba_engine::sampler::{SamplerConfig, SamplerError};

#[test]
fn defaults_match_the_requested_sampled_instruct_profile() {
    assert_eq!(
        QwenSamplingConfig::default(),
        QwenSamplingConfig {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.80,
            min_p: 0.0,
            presence_penalty: 1.5,
            repetition_penalty: 1.0,
        }
    );
    assert_eq!(SamplerConfig::default().temperature, 1.0);
    assert_eq!(SamplerConfig::default().top_k, 64);
    assert_eq!(SamplerConfig::default().top_p, 0.95);
}

#[test]
fn presence_is_once_per_generated_token_and_does_not_include_prompt_history() {
    let logits = [4.0, 2.0, -1.0];
    assert_eq!(apply_presence_penalty(&logits, &[], 1.5).unwrap(), logits);
    assert_eq!(
        apply_presence_penalty(&logits, &[0, 0, 2, 0], 1.5).unwrap(),
        [2.5, 2.0, -2.5]
    );
}

#[test]
fn greedy_applies_presence_before_argmax_and_ties_choose_lowest_id() {
    let mut sampler = QwenSampler::new(QwenSamplingConfig::greedy(), 3).unwrap();
    assert_eq!(sampler.sample(&[2.0, 1.0, 0.0], &[0]).unwrap(), 1);

    let mut tied = QwenSampler::new(QwenSamplingConfig::greedy(), 4).unwrap();
    assert_eq!(tied.sample(&[1.0, 1.0, 0.0], &[]).unwrap(), 0);
    assert_eq!(
        tied.distribution(&[1.0, 1.0, 0.0], &[]).unwrap(),
        [(0, 1.0)]
    );
}

#[test]
fn sampled_distribution_applies_presence_before_temperature_and_filters() {
    let config = QwenSamplingConfig {
        top_k: 2,
        top_p: 1.0,
        ..QwenSamplingConfig::default()
    };
    let sampler = QwenSampler::new(config, 5).unwrap();
    let distribution = sampler.distribution(&[4.0, 3.5, 0.0], &[0]).unwrap();
    assert_eq!(distribution.len(), 2);
    assert_eq!(distribution[0].0, 1);
    assert_eq!(distribution.iter().map(|(_, p)| p).sum::<f32>(), 1.0);
}

#[test]
fn min_p_zero_and_top_p_one_preserve_the_complete_finite_vocabulary_support() {
    let config = QwenSamplingConfig {
        top_k: 20,
        top_p: 1.0,
        ..QwenSamplingConfig::default()
    };
    let sampler = QwenSampler::new(config, 8).unwrap();
    let distribution = sampler.distribution(&[0.0, 1.0, 2.0], &[]).unwrap();
    assert_eq!(
        distribution.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        [2, 1, 0]
    );
    assert!(
        distribution
            .iter()
            .all(|(_, probability)| *probability > 0.0)
    );
    assert!((distribution.iter().map(|(_, p)| p).sum::<f32>() - 1.0).abs() < 1e-6);
}

#[test]
fn repeated_prefix_membership_penalizes_once_and_changes_distribution() {
    let sampler = QwenSampler::new(
        QwenSamplingConfig {
            top_k: 3,
            top_p: 1.0,
            ..QwenSamplingConfig::default()
        },
        6,
    )
    .unwrap();
    let once = sampler.distribution(&[2.0, 1.0, 0.0], &[0]).unwrap();
    let repeated = sampler.distribution(&[2.0, 1.0, 0.0], &[0, 0, 0]).unwrap();
    assert_eq!(once, repeated);
    assert_eq!(once[0].0, 1);
}

#[test]
fn same_seed_and_prefix_produce_the_same_sample_sequence() {
    let mut left = QwenSampler::new(QwenSamplingConfig::default(), 91).unwrap();
    let mut right = QwenSampler::new(QwenSamplingConfig::default(), 91).unwrap();
    for prefix in [&[][..], &[1][..], &[1, 3, 1][..]] {
        assert_eq!(
            left.sample(&[2.0, 1.8, 1.0, 0.2], prefix).unwrap(),
            right.sample(&[2.0, 1.8, 1.0, 0.2], prefix).unwrap()
        );
    }
}

#[test]
fn invalid_settings_logits_and_history_are_reported() {
    assert!(matches!(
        QwenSampler::new(
            QwenSamplingConfig {
                presence_penalty: f32::NAN,
                ..QwenSamplingConfig::default()
            },
            1
        ),
        Err(QwenSamplingError::InvalidPresencePenalty)
    ));
    assert!(matches!(
        QwenSampler::new(
            QwenSamplingConfig {
                temperature: f32::NAN,
                ..QwenSamplingConfig::default()
            },
            1
        ),
        Err(QwenSamplingError::Sampler(SamplerError::InvalidTemperature))
    ));
    assert!(matches!(
        QwenSampler::new(
            QwenSamplingConfig {
                top_k: 0,
                ..QwenSamplingConfig::default()
            },
            1
        ),
        Err(QwenSamplingError::Sampler(SamplerError::InvalidTopK))
    ));
    assert!(matches!(
        QwenSampler::new(
            QwenSamplingConfig {
                top_p: 0.0,
                ..QwenSamplingConfig::default()
            },
            1
        ),
        Err(QwenSamplingError::Sampler(SamplerError::InvalidTopP))
    ));
    assert!(matches!(
        QwenSampler::new(
            QwenSamplingConfig {
                min_p: 1.1,
                ..QwenSamplingConfig::default()
            },
            1
        ),
        Err(QwenSamplingError::Sampler(SamplerError::InvalidMinP))
    ));
    assert!(matches!(
        QwenSampler::new(
            QwenSamplingConfig {
                repetition_penalty: 0.5,
                ..QwenSamplingConfig::default()
            },
            1
        ),
        Err(QwenSamplingError::Sampler(
            SamplerError::InvalidRepetitionPenalty
        ))
    ));
    assert!(matches!(
        apply_presence_penalty(&[1.0], &[1], 1.5),
        Err(QwenSamplingError::Sampler(
            SamplerError::InvalidHistoryToken { .. }
        ))
    ));
    assert!(matches!(
        apply_presence_penalty(&[f32::MAX], &[0], -f32::MAX),
        Err(QwenSamplingError::InvalidAdjustedLogits)
    ));
    assert!(matches!(
        apply_presence_penalty(&[f32::NAN], &[], 1.5),
        Err(QwenSamplingError::Sampler(SamplerError::InvalidLogits))
    ));
}
