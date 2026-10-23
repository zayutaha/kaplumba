//! Exact sampled speculative-decoding reference over explicit distributions.

use std::collections::HashMap;

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SpeculativeSamplingError {
    #[error("distribution must contain at least one token")]
    EmptyDistribution,
    #[error("distribution contains an invalid probability")]
    InvalidProbability,
    #[error("distribution probabilities must sum to one")]
    NonNormalized,
    #[error("distribution contains duplicate token IDs")]
    DuplicateToken,
    #[error("proposal token has zero proposal probability")]
    ZeroProposalProbability,
    #[error("acceptance and correction draws must be finite and in [0, 1)")]
    InvalidDraw,
    #[error("rejection residual has no probability mass")]
    EmptyResidual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeculativeOutcome {
    Accepted(u32),
    Corrected(u32),
}

/// Decide one speculative token using the exact target correction equations.
/// `target` and `proposal` are normalized sparse distributions, including each
/// distribution's post-filter probabilities rather than its raw logits.
pub fn accept_or_correct(
    target: &[(u32, f32)],
    proposal: &[(u32, f32)],
    proposed_token: u32,
    acceptance_draw: f32,
    correction_draw: f32,
) -> Result<SpeculativeOutcome, SpeculativeSamplingError> {
    validate_draw(acceptance_draw)?;
    validate_draw(correction_draw)?;
    let target = index_distribution(target)?;
    let proposal = index_distribution(proposal)?;
    let target_probability = target.get(&proposed_token).copied().unwrap_or(0.0);
    let proposal_probability = proposal
        .get(&proposed_token)
        .copied()
        .filter(|probability| *probability > 0.0)
        .ok_or(SpeculativeSamplingError::ZeroProposalProbability)?;

    let acceptance_probability = (target_probability / proposal_probability).min(1.0);
    if acceptance_draw < acceptance_probability {
        return Ok(SpeculativeOutcome::Accepted(proposed_token));
    }

    let mut residual = target
        .iter()
        .filter_map(|(token, target_probability)| {
            let proposal_probability = proposal.get(token).copied().unwrap_or(0.0);
            let mass = (target_probability - proposal_probability).max(0.0);
            (mass > 0.0).then_some((*token, mass))
        })
        .collect::<Vec<_>>();
    let residual_total = residual.iter().map(|(_, mass)| *mass).sum::<f32>();
    if !residual_total.is_finite() || residual_total <= 0.0 {
        return Err(SpeculativeSamplingError::EmptyResidual);
    }
    for (_, mass) in &mut residual {
        *mass /= residual_total;
    }
    let token = draw_distribution(&residual, correction_draw)?;
    Ok(SpeculativeOutcome::Corrected(token))
}

fn index_distribution(
    distribution: &[(u32, f32)],
) -> Result<HashMap<u32, f32>, SpeculativeSamplingError> {
    if distribution.is_empty() {
        return Err(SpeculativeSamplingError::EmptyDistribution);
    }
    let mut indexed = HashMap::with_capacity(distribution.len());
    let mut total = 0.0f32;
    for (token, probability) in distribution.iter().copied() {
        if !probability.is_finite() || probability < 0.0 {
            return Err(SpeculativeSamplingError::InvalidProbability);
        }
        if indexed.insert(token, probability).is_some() {
            return Err(SpeculativeSamplingError::DuplicateToken);
        }
        total += probability;
    }
    if !total.is_finite() || (total - 1.0).abs() > 1e-4 {
        return Err(SpeculativeSamplingError::NonNormalized);
    }
    Ok(indexed)
}

fn validate_draw(draw: f32) -> Result<(), SpeculativeSamplingError> {
    if !draw.is_finite() || !(0.0..1.0).contains(&draw) {
        return Err(SpeculativeSamplingError::InvalidDraw);
    }
    Ok(())
}

fn draw_distribution(
    distribution: &[(u32, f32)],
    draw: f32,
) -> Result<u32, SpeculativeSamplingError> {
    let mut cumulative = 0.0f32;
    let mut last_positive = None;
    for (token, probability) in distribution.iter().copied() {
        if probability > 0.0 {
            last_positive = Some(token);
        }
        cumulative += probability;
        if draw < cumulative {
            return Ok(token);
        }
    }
    last_positive.ok_or(SpeculativeSamplingError::EmptyResidual)
}
