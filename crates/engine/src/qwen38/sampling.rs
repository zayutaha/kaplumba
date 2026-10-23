use std::collections::HashSet;

use thiserror::Error;

use crate::sampler::{
    AdvancedSamplerConfig, Sampler, SamplerConfig, SamplerError, min_p_filter, nucleus_filter,
    penalize_logits, top_k_order,
};

/// Qwen's checkpoint-specific generation policy. `Default` is the requested
/// sampled Instruct profile; [`Self::greedy`] changes only temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QwenSamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
}

impl Default for QwenSamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.80,
            min_p: 0.0,
            presence_penalty: 1.5,
            repetition_penalty: 1.0,
        }
    }
}

impl QwenSamplingConfig {
    /// Greedy decoding still applies presence and repetition penalties, then
    /// takes the lowest-token-ID argmax. Stochastic filters do not alter it.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            ..Self::default()
        }
    }

    pub fn validate(self) -> Result<(), QwenSamplingError> {
        if !self.presence_penalty.is_finite() {
            return Err(QwenSamplingError::InvalidPresencePenalty);
        }
        // Delegate shared temperature/top-k/top-p/min-p/repetition checks to
        // the production sampler so the Qwen defaults obey the same bounds.
        Sampler::new_with_advanced(
            SamplerConfig {
                temperature: self.temperature,
                top_k: self.top_k,
                top_p: self.top_p,
            },
            AdvancedSamplerConfig {
                min_p: self.min_p,
                repetition_penalty: self.repetition_penalty,
            },
            1,
        )?;
        Ok(())
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum QwenSamplingError {
    #[error("presence penalty must be finite")]
    InvalidPresencePenalty,
    #[error("presence penalty produced a non-finite logit")]
    InvalidAdjustedLogits,
    #[error(transparent)]
    Sampler(#[from] SamplerError),
}

/// Subtract the presence penalty once per distinct token in the generated
/// reply prefix. Prompt tokens are intentionally not accepted by this API.
pub fn apply_presence_penalty(
    logits: &[f32],
    generated_prefix: &[u32],
    penalty: f32,
) -> Result<Vec<f32>, QwenSamplingError> {
    if !penalty.is_finite() {
        return Err(QwenSamplingError::InvalidPresencePenalty);
    }
    if logits.is_empty() || logits.iter().any(|value| !value.is_finite()) {
        return Err(QwenSamplingError::Sampler(SamplerError::InvalidLogits));
    }

    let mut adjusted = logits.to_vec();
    if penalty == 0.0 {
        return Ok(adjusted);
    }
    let mut seen = HashSet::with_capacity(generated_prefix.len());
    for token in generated_prefix.iter().copied() {
        if !seen.insert(token) {
            continue;
        }
        let Some(value) = adjusted.get_mut(token as usize) else {
            return Err(QwenSamplingError::Sampler(
                SamplerError::InvalidHistoryToken {
                    id: token,
                    vocab: logits.len(),
                },
            ));
        };
        *value -= penalty;
        if !value.is_finite() {
            return Err(QwenSamplingError::InvalidAdjustedLogits);
        }
    }
    Ok(adjusted)
}

/// CPU sampler and distribution reference for Qwen target/MTP verification.
/// The supplied prefix contains generated reply tokens only; callers must
/// checkpoint and roll it back alongside any speculative state.
pub struct QwenSampler {
    config: QwenSamplingConfig,
    sampler: Sampler,
}

impl QwenSampler {
    pub fn new(config: QwenSamplingConfig, seed: u64) -> Result<Self, QwenSamplingError> {
        config.validate()?;
        let sampler = Sampler::new_with_advanced(
            SamplerConfig {
                temperature: config.temperature,
                top_k: config.top_k,
                top_p: config.top_p,
            },
            AdvancedSamplerConfig {
                min_p: config.min_p,
                repetition_penalty: config.repetition_penalty,
            },
            seed,
        )?;
        Ok(Self { config, sampler })
    }

    pub fn config(&self) -> QwenSamplingConfig {
        self.config
    }

    /// Return the target distribution after penalties and filters. The order
    /// is: presence subtraction, repetition penalty, temperature, top-k,
    /// min-p, top-p, normalization. Greedy returns a point mass after penalties.
    pub fn distribution(
        &self,
        logits: &[f32],
        generated_prefix: &[u32],
    ) -> Result<Vec<(u32, f32)>, QwenSamplingError> {
        let with_presence =
            apply_presence_penalty(logits, generated_prefix, self.config.presence_penalty)?;
        let adjusted = penalize_logits(
            &with_presence,
            generated_prefix,
            self.config.repetition_penalty,
        )?;
        if adjusted.is_empty() || adjusted.iter().any(|value| !value.is_finite()) {
            return Err(QwenSamplingError::Sampler(SamplerError::InvalidLogits));
        }
        if self.config.temperature == 0.0 {
            let token = top_k_order(&adjusted, 1)[0] as u32;
            return Ok(vec![(token, 1.0)]);
        }

        let order = top_k_order(&adjusted, self.config.top_k);
        let maximum = adjusted[order[0]];
        let ranked = order
            .iter()
            .map(|index| {
                (
                    *index as u32,
                    ((adjusted[*index] - maximum) / self.config.temperature).exp(),
                )
            })
            .collect::<Vec<_>>();
        if ranked.iter().any(|(_, weight)| !weight.is_finite()) {
            return Err(QwenSamplingError::Sampler(SamplerError::InvalidLogits));
        }
        let min_p = min_p_filter(&ranked, self.config.min_p)?;
        let kept = nucleus_filter(&min_p, self.config.top_p)?;
        let total = kept.iter().map(|(_, weight)| *weight).sum::<f32>();
        if !total.is_finite() || total <= 0.0 {
            return Err(QwenSamplingError::Sampler(SamplerError::InvalidLogits));
        }
        Ok(kept
            .into_iter()
            .map(|(token, weight)| (token, weight / total))
            .collect())
    }

    pub fn sample(
        &mut self,
        logits: &[f32],
        generated_prefix: &[u32],
    ) -> Result<u32, QwenSamplingError> {
        let adjusted =
            apply_presence_penalty(logits, generated_prefix, self.config.presence_penalty)?;
        Ok(self
            .sampler
            .sample_with_history(&adjusted, generated_prefix)?)
    }

    /// Draw using the same RNG stream as [`Self::sample`], for exact speculative
    /// acceptance and corrected-residual sampling in later MTP tasks.
    pub fn sample_distribution(
        &mut self,
        probabilities: &[(u32, f32)],
    ) -> Result<u32, QwenSamplingError> {
        Ok(self.sampler.sample_distribution(probabilities)?)
    }

    pub fn uniform(&mut self) -> f32 {
        self.sampler.uniform()
    }
}
