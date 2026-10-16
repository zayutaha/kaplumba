//! Native Gemma 4 MTP generation over the target's retained GPU KV cache.
//!
//! This entry point is opt-in and intentionally separate from ordinary
//! generation until the exact-round and long-context gates pass.

use half::f16;
use thiserror::Error;

use crate::drafter_model::DrafterModel;
use crate::generate::DEFAULT_CONTEXT_LIMIT;
use crate::model::{ModelError, TextModel};
use crate::sampler::{Sampler, SamplerConfig, SamplerError};

#[derive(Clone, Copy, Debug)]
pub struct NativeMtpConfig {
    pub proposals: usize,
    /// Assistant proposal temperature; target sampling stays `sampler`.
    pub draft_temperature: f32,
    /// Assistant proposal nucleus; target nucleus stays `sampler.top_p`.
    pub draft_top_p: f32,
    pub max_new_tokens: usize,
    pub context_limit: usize,
    pub sampler: SamplerConfig,
    pub seed: u64,
}

impl Default for NativeMtpConfig {
    fn default() -> Self {
        Self {
            proposals: 3,
            draft_temperature: 1.0,
            draft_top_p: 0.95,
            max_new_tokens: 256,
            context_limit: DEFAULT_CONTEXT_LIMIT,
            sampler: SamplerConfig::default(),
            seed: 42,
        }
    }
}

#[derive(Debug, Default)]
pub struct NativeMtpResult {
    pub token_ids: Vec<u32>,
    pub rounds: usize,
    pub proposed_tokens: usize,
    pub accepted_proposals: usize,
    pub verified_rows: usize,
}

#[derive(Debug, Error)]
pub enum NativeMtpError {
    #[error("native MTP proposals must be in 1..=5")]
    InvalidProposalCount,
    #[error("native MTP context limit reached before a verification row can run")]
    ContextLimit,
    #[error("native MTP target and assistant hidden shapes disagree")]
    HiddenShape,
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Drafter(#[from] crate::drafter_model::DrafterError),
    #[error(transparent)]
    Sampler(#[from] SamplerError),
}

/// Generate IDs using native MTP verification. Greedy mode matches ordinary
/// decode token-for-token. Sampled mode uses p/q acceptance and residual
/// correction to preserve the target distribution; its fixed-seed token stream
/// is not expected to match ordinary sequential sampling.
pub fn generate_native_mtp(
    target: &mut TextModel,
    drafter: &DrafterModel,
    prompt_ids: &[u32],
    config: NativeMtpConfig,
    eos_ids: &[u32],
) -> Result<NativeMtpResult, NativeMtpError> {
    if !(1..=5).contains(&config.proposals) {
        return Err(NativeMtpError::InvalidProposalCount);
    }
    if prompt_ids.is_empty() || config.max_new_tokens == 0 {
        return Ok(NativeMtpResult::default());
    }
    if prompt_ids.len() > config.context_limit {
        return Err(NativeMtpError::ContextLimit);
    }

    target.reset_gpu_caches();
    let positions: Vec<u32> = (0..prompt_ids.len())
        .map(|position| position as u32)
        .collect();
    let (target_hidden, prompt_logits) = target.forward_with_hidden(prompt_ids, &positions)?;
    let mut sampler = Sampler::new(config.sampler, config.seed)?;
    let first = select_target_token(
        &prompt_logits,
        &mut sampler,
        config.sampler.temperature == 0.0,
    )?;
    let mut result = NativeMtpResult::default();
    if eos_ids.contains(&first) {
        return Ok(result);
    }
    result.token_ids.push(first);

    let hidden_size = target.hidden_size();
    let vocab_size = target.vocab_size();
    if hidden_size != 5376 || target_hidden.len() != hidden_size {
        return Err(NativeMtpError::HiddenShape);
    }
    let mut previous_hidden = target_hidden;
    let mut pending = first;
    let mut next_position = prompt_ids.len();
    let greedy = config.sampler.temperature == 0.0;
    let draft_sampler_config = SamplerConfig {
        temperature: config.draft_temperature,
        top_p: config.draft_top_p,
        ..config.sampler
    };
    let mut draft_sampler =
        Sampler::new(draft_sampler_config, config.seed ^ 0xd1b5_4a32_d192_ed03)?;
    let mut did_replay_prefix = false;

    while result.token_ids.len() < config.max_new_tokens {
        if next_position >= config.context_limit {
            return Err(NativeMtpError::ContextLimit);
        }
        let remaining = config.max_new_tokens - result.token_ids.len();
        let context_rows = config.context_limit - next_position;
        // The last target row produces a bonus/correction token, so the number
        // of assistant proposals is one less than the remaining output budget.
        let proposal_count = config
            .proposals
            .min(remaining.saturating_sub(1))
            .min(context_rows.saturating_sub(1));

        let mut sequential_row0 = if std::env::var_os("KAPLUMBA_MTP_COMPARE_ROW0").is_some() {
            let (_, logits) = target.forward_with_hidden(&[pending], &[next_position as u32])?;
            target.retract_gpu_caches(1);
            Some(greedy_argmax(&logits))
        } else {
            None
        };

        if !did_replay_prefix
            && result.token_ids.len() >= 32
            && std::env::var_os("KAPLUMBA_MTP_REPLAY_PREFIX").is_some()
        {
            let stale_row0 = sequential_row0;
            target.reset_gpu_caches();
            let prompt_positions: Vec<u32> = (0..prompt_ids.len())
                .map(|position| position as u32)
                .collect();
            let (mut clean_hidden, _) =
                target.forward_with_hidden(prompt_ids, &prompt_positions)?;
            for (index, token) in result.token_ids[..result.token_ids.len() - 1]
                .iter()
                .enumerate()
            {
                let position = prompt_ids.len() + index;
                let (hidden, _) = target.forward_with_hidden(&[*token], &[position as u32])?;
                clean_hidden = hidden;
            }
            previous_hidden.copy_from_slice(&clean_hidden);
            let (_, clean_logits) =
                target.forward_with_hidden(&[pending], &[next_position as u32])?;
            target.retract_gpu_caches(1);
            sequential_row0 = Some(greedy_argmax(&clean_logits));
            eprintln!(
                "MTP_CACHE_REPLAY pos={} pending={} live_argmax={:?} clean_argmax={}",
                next_position,
                pending,
                stale_row0,
                sequential_row0.expect("clean row present")
            );
            did_replay_prefix = true;
        }

        let shared = target.shared_kv_views()?;
        let assistant_position = next_position - 1;
        let initial_input = mtp_input(target.embedding(&[pending]), &previous_hidden)?;
        let mut draft_input = initial_input;
        let mut proposals = Vec::with_capacity(proposal_count);
        let mut proposal_distributions = Vec::with_capacity(proposal_count);
        for index in 0..proposal_count {
            let (step, logits) = drafter.forward_gpu(&draft_input, &shared, assistant_position)?;
            let proposed = if greedy {
                greedy_argmax(&logits)
            } else {
                let row = logits
                    .iter()
                    .map(|bits| f16::from_bits(*bits).to_f32())
                    .collect::<Vec<_>>();
                let distribution = draft_sampler.distribution(&row)?;
                let proposed = draft_sampler.sample_distribution(&distribution)?;
                proposal_distributions.push(distribution);
                proposed
            };
            proposals.push(proposed);
            if index + 1 < proposal_count {
                draft_input = mtp_input(target.embedding(&[proposed]), &step.last_hidden)?;
            }
        }
        result.proposed_tokens += proposals.len();
        if !target.shared_kv_views_are_current(&shared) {
            return Err(ModelError::InvalidInput(
                "native MTP shared KV view became stale during drafting".to_string(),
            )
            .into());
        }

        let mut verify_tokens = Vec::with_capacity(proposal_count + 1);
        verify_tokens.push(pending);
        verify_tokens.extend_from_slice(&proposals);
        let verify_positions: Vec<u32> = (next_position..next_position + verify_tokens.len())
            .map(|position| position as u32)
            .collect();
        let (verified_hidden, verified_logits) =
            target.forward_verify_with_hidden(&verify_tokens, &verify_positions)?;
        let rows = proposal_count + 1;
        if verified_hidden.len() != rows * hidden_size || verified_logits.len() != rows * vocab_size
        {
            return Err(NativeMtpError::HiddenShape);
        }
        if let Some(sequential) = sequential_row0 {
            let batch = greedy_argmax(&verified_logits[..vocab_size]);
            eprintln!(
                "MTP_ROW0_COMPARE pos={} pending={} sequential={} batched={} exact={}",
                next_position,
                pending,
                sequential,
                batch,
                sequential == batch
            );
        }

        let mut processed_rows = 0usize;
        let mut next_pending = None;
        let mut verified_tokens = Vec::with_capacity(rows);
        let mut accepted_this_round = 0usize;
        for row in 0..rows {
            let logits = &verified_logits[row * vocab_size..(row + 1) * vocab_size];
            let target_row = logits
                .iter()
                .map(|bits| f16::from_bits(*bits).to_f32())
                .collect::<Vec<_>>();
            let target_distribution = if greedy {
                Vec::new()
            } else {
                sampler.distribution(&target_row)?
            };
            let (token, proposal_accepted) = if row < proposal_count {
                if greedy {
                    let token = greedy_argmax(logits);
                    (token, token == proposals[row])
                } else {
                    let proposal = proposals[row];
                    let p = distribution_probability(&target_distribution, proposal);
                    let q = distribution_probability(&proposal_distributions[row], proposal);
                    let accepted = q > 0.0 && sampler.uniform() < (p / q).min(1.0);
                    if accepted {
                        (proposal, true)
                    } else {
                        let residual = residual_distribution(
                            &target_distribution,
                            &proposal_distributions[row],
                        );
                        (sampler.sample_distribution(&residual)?, false)
                    }
                }
            } else {
                (
                    if greedy {
                        greedy_argmax(logits)
                    } else {
                        sampler.sample_distribution(&target_distribution)?
                    },
                    false,
                )
            };
            verified_tokens.push(token);
            processed_rows = row + 1;
            next_pending = Some(token);
            result.verified_rows += 1;

            if row < proposal_count && proposal_accepted {
                result.accepted_proposals += 1;
                accepted_this_round += 1;
            } else {
                if !eos_ids.contains(&token) {
                    result.token_ids.push(token);
                }
                if eos_ids.contains(&token) {
                    next_pending = None;
                }
                break;
            }
            if eos_ids.contains(&token) {
                next_pending = None;
                break;
            }
            result.token_ids.push(token);
        }

        let rejected_rows = rows - processed_rows;
        if rejected_rows > 0 {
            target.retract_gpu_caches(rejected_rows);
        }
        let last_hidden_start = (processed_rows - 1) * hidden_size;
        previous_hidden
            .copy_from_slice(&verified_hidden[last_hidden_start..last_hidden_start + hidden_size]);
        next_position += processed_rows;
        result.rounds += 1;

        if std::env::var_os("KAPLUMBA_MTP_TRACE").is_some() {
            eprintln!(
                "MTP_TRACE round={} pos={} pending={} proposals={:?} verified={:?} accepted={} kept_rows={} rolled_back={}",
                result.rounds,
                next_position - processed_rows,
                pending,
                proposals,
                verified_tokens,
                accepted_this_round,
                processed_rows,
                rejected_rows,
            );
        }

        if next_pending.is_none() || result.token_ids.len() >= config.max_new_tokens {
            break;
        }
        pending = next_pending.expect("checked above");
    }
    Ok(result)
}

fn mtp_input(
    target_embedding: Vec<u16>,
    previous_hidden: &[u16],
) -> Result<Vec<u16>, NativeMtpError> {
    if target_embedding.len() != 5376 || previous_hidden.len() != 5376 {
        return Err(NativeMtpError::HiddenShape);
    }
    let mut input = Vec::with_capacity(2 * 5376);
    input.extend_from_slice(&target_embedding);
    input.extend_from_slice(previous_hidden);
    Ok(input)
}

fn greedy_argmax(logits: &[u16]) -> u32 {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, bits) in logits.iter().enumerate() {
        let value = f16::from_bits(*bits).to_f32();
        if value > best_value {
            best = index;
            best_value = value;
        }
    }
    best as u32
}

fn distribution_probability(distribution: &[(u32, f32)], token: u32) -> f32 {
    distribution
        .iter()
        .find_map(|(candidate, probability)| (*candidate == token).then_some(*probability))
        .unwrap_or(0.0)
}

fn residual_distribution(target: &[(u32, f32)], draft: &[(u32, f32)]) -> Vec<(u32, f32)> {
    let mut residual = target
        .iter()
        .filter_map(|(token, probability)| {
            let draft_probability = distribution_probability(draft, *token);
            let difference = (*probability - draft_probability).max(0.0);
            (difference > 0.0).then_some((*token, difference))
        })
        .collect::<Vec<_>>();
    let total = residual
        .iter()
        .map(|(_, probability)| *probability)
        .sum::<f32>();
    if total <= f32::EPSILON {
        return target.to_vec();
    }
    for (_, probability) in &mut residual {
        *probability /= total;
    }
    residual
}

fn select_target_token(
    logits: &[u16],
    sampler: &mut Sampler,
    greedy: bool,
) -> Result<u32, NativeMtpError> {
    if greedy {
        return Ok(greedy_argmax(logits));
    }
    let row: Vec<f32> = logits
        .iter()
        .map(|bits| f16::from_bits(*bits).to_f32())
        .collect();
    Ok(sampler.sample(&row)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assistant_argmax_preserves_target_tie_rule() {
        let logits = [
            f16::from_f32(1.0).to_bits(),
            f16::from_f32(3.0).to_bits(),
            f16::from_f32(3.0).to_bits(),
            f16::from_f32(-2.0).to_bits(),
        ];
        assert_eq!(greedy_argmax(&logits), 1);
    }

    #[test]
    fn mtp_input_keeps_scaled_embedding_before_target_hidden() {
        let mut embedding = vec![0u16; 5376];
        let mut hidden = vec![0u16; 5376];
        embedding[0] = 11;
        embedding[5375] = 12;
        hidden[0] = 21;
        hidden[5375] = 22;
        let input = mtp_input(embedding, &hidden).expect("MTP input");
        assert_eq!(&input[..5376][..1], &[11]);
        assert_eq!(input[5375], 12);
        assert_eq!(input[5376], 21);
        assert_eq!(input[10751], 22);
    }

    #[test]
    fn residual_distribution_has_exact_target_residual_mass() {
        let target = [(1, 0.6), (2, 0.4)];
        let draft = [(1, 0.2), (2, 0.5), (3, 0.3)];
        let residual = residual_distribution(&target, &draft);
        assert_eq!(residual.len(), 1);
        assert_eq!(residual[0].0, 1);
        assert!((residual[0].1 - 1.0).abs() < 1e-6);

        let equal = [(1, 0.25), (2, 0.75)];
        assert_eq!(residual_distribution(&equal, &equal), equal);
    }

    #[test]
    fn speculative_acceptance_plus_residual_reconstructs_target_distribution() {
        let target = [(1, 0.7), (2, 0.3)];
        let draft = [(1, 0.2), (2, 0.3), (3, 0.5)];
        let residual = residual_distribution(&target, &draft);
        let rejection_probability = target
            .iter()
            .map(|(token, p)| (p - distribution_probability(&draft, *token)).max(0.0))
            .sum::<f32>();
        let accepted_mass = target
            .iter()
            .map(|(token, p)| p.min(distribution_probability(&draft, *token)))
            .collect::<Vec<_>>();
        for (index, (token, target_probability)) in target.iter().enumerate() {
            let correction = rejection_probability * distribution_probability(&residual, *token);
            assert!((accepted_mass[index] + correction - target_probability).abs() < 1e-6);
        }
        assert_eq!(distribution_probability(&residual, 3), 0.0);
    }
}
