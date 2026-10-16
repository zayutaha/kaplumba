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
    /// Assistant proposal top-k; target top-k stays `sampler.top_k`.
    pub draft_top_k: usize,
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
            draft_top_k: 64,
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

/// Generate IDs using native MTP verification. Greedy and sampled modes match
/// ordinary decode token-for-token. Sampled proposals use a clone of the
/// target RNG cursor and are accepted only when they equal the target sample.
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
        top_k: config.draft_top_k,
        top_p: config.draft_top_p,
        ..config.sampler
    };
    const SWEEP_TEMPERATURES: [f32; 6] = [0.0, 0.2, 0.5, 0.8, 1.0, 1.5];
    const SWEEP_TOP_KS: [usize; 4] = [16, 32, 64, 128];
    const SWEEP_TOP_PS: [f32; 2] = [0.95, 1.0];
    let sweep_enabled = std::env::var_os("KAPLUMBA_MTP_TEMPERATURE_SWEEP").is_some();
    let sweep_configs = if sweep_enabled {
        let mut configs = Vec::new();
        for temperature in SWEEP_TEMPERATURES {
            for top_k in SWEEP_TOP_KS {
                for top_p in SWEEP_TOP_PS {
                    configs.push((
                        temperature,
                        top_k,
                        top_p,
                        Sampler::new(
                            SamplerConfig {
                                temperature,
                                top_k,
                                top_p,
                            },
                            1,
                        )?,
                    ));
                }
            }
        }
        Some(configs)
    } else {
        None
    };
    let mut sweep_overlap = sweep_configs
        .as_ref()
        .map(|configs| vec![0.0_f64; configs.len()])
        .unwrap_or_default();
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

        let shared = target.shared_kv_views()?;
        let assistant_position = next_position - 1;
        let initial_input = mtp_input(target.embedding(&[pending]), &previous_hidden)?;
        let mut draft_input = initial_input;
        // Mirror the target's next random draws for this round. This clone is
        // discarded after verification, so rejected draft suffixes never move
        // the target RNG cursor.
        let mut draft_sampler = sampler.clone();
        draft_sampler.set_config(draft_sampler_config)?;
        let mut proposals = Vec::with_capacity(proposal_count);
        let mut proposal_logit_rows = Vec::with_capacity(proposal_count);
        for index in 0..proposal_count {
            let (step, logits) = drafter.forward_gpu(&draft_input, &shared, assistant_position)?;
            let proposed = if greedy {
                greedy_argmax(&logits)
            } else {
                let row = logits
                    .iter()
                    .map(|bits| f16::from_bits(*bits).to_f32())
                    .collect::<Vec<_>>();
                if sweep_enabled {
                    proposal_logit_rows.push(row.clone());
                }
                let distribution = draft_sampler.distribution(&row)?;
                let proposed = draft_sampler.sample_distribution(&distribution)?;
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
        let rows = proposal_count + 1;
        if verify_tokens.len() != rows {
            return Err(NativeMtpError::HiddenShape);
        }

        let mut processed_rows = 0usize;
        let mut next_pending = None;
        let mut verified_tokens = Vec::with_capacity(rows);
        let mut accepted_this_round = 0usize;
        let mut last_target_hidden = None;
        for row in 0..rows {
            // Keep target arithmetic and RNG draw order identical to ordinary
            // single-token decode. The prior batched verifier changed sampled
            // row-zero decisions at short context, so it cannot serve as the
            // exact-output acceptance path yet.
            let position = next_position + row;
            let (target_hidden, logits) =
                target.forward_with_hidden(&[verify_tokens[row]], &[position as u32])?;
            if target_hidden.len() != hidden_size || logits.len() != vocab_size {
                return Err(NativeMtpError::HiddenShape);
            }
            last_target_hidden = Some(target_hidden);
            let target_row = logits
                .iter()
                .map(|bits| f16::from_bits(*bits).to_f32())
                .collect::<Vec<_>>();
            let target_distribution = if greedy {
                Vec::new()
            } else {
                sampler.distribution(&target_row)?
            };
            if row < proposal_count && sweep_enabled && !greedy {
                for (index, (_, _, _, sweep_sampler)) in sweep_configs
                    .as_ref()
                    .expect("enabled proposal sweep")
                    .iter()
                    .enumerate()
                {
                    let q = sweep_sampler.distribution(&proposal_logit_rows[row])?;
                    sweep_overlap[index] +=
                        common_uniform_agreement(&target_distribution, &q) as f64;
                }
            }
            let (token, proposal_accepted) = if row < proposal_count {
                if greedy {
                    let token = greedy_argmax(&logits);
                    (token, token == proposals[row])
                } else {
                    let token = sampler.sample(&target_row)?;
                    (token, token == proposals[row])
                }
            } else {
                (
                    if greedy {
                        greedy_argmax(&logits)
                    } else {
                        sampler.sample(&target_row)?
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

        previous_hidden.copy_from_slice(
            &last_target_hidden
                .as_deref()
                .ok_or(NativeMtpError::HiddenShape)?,
        );
        next_position += processed_rows;
        result.rounds += 1;

        if std::env::var_os("KAPLUMBA_MTP_TRACE").is_some() {
            eprintln!(
                "MTP_TRACE round={} pos={} pending={} proposals={:?} verified={:?} accepted={} kept_rows={} rolled_back=0",
                result.rounds,
                next_position - processed_rows,
                pending,
                proposals,
                verified_tokens,
                accepted_this_round,
                processed_rows,
            );
        }

        if next_pending.is_none() || result.token_ids.len() >= config.max_new_tokens {
            break;
        }
        pending = next_pending.expect("checked above");
    }
    if sweep_enabled {
        for ((temperature, top_k, top_p, _), accepted_mass) in sweep_configs
            .as_ref()
            .expect("enabled proposal sweep")
            .iter()
            .zip(sweep_overlap)
        {
            let rate = accepted_mass / result.proposed_tokens.max(1) as f64;
            eprintln!(
                "MTP_PROPOSAL_SWEEP temperature={temperature:.2} top_k={top_k} top_p={top_p:.2} expected_same_seed_acceptance={rate:.4} proposals={}",
                result.proposed_tokens
            );
        }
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

fn common_uniform_agreement(p: &[(u32, f32)], q: &[(u32, f32)]) -> f32 {
    let mut p_start = 0.0_f64;
    let mut agreement = 0.0_f64;
    for (p_token, p_probability) in p {
        let p_end = p_start + f64::from(*p_probability);
        let mut q_start = 0.0_f64;
        for (q_token, q_probability) in q {
            let q_end = q_start + f64::from(*q_probability);
            if p_token == q_token {
                agreement += (p_end.min(q_end) - p_start.max(q_start)).max(0.0);
            }
            q_start = q_end;
        }
        p_start = p_end;
    }
    agreement.clamp(0.0, 1.0) as f32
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
    fn same_rng_draws_preserve_stream_when_proposal_matches_target_sample() {
        let p = [(7, 0.55), (9, 0.30), (2, 0.15)];
        let q = [(7, 0.55), (9, 0.30), (2, 0.15)];
        assert_eq!(common_uniform_agreement(&p, &q), 1.0);

        let different_cdfs = [(9, 0.30), (7, 0.55), (2, 0.15)];
        assert!(common_uniform_agreement(&p, &different_cdfs) < 1.0);
        assert!(common_uniform_agreement(&p, &different_cdfs) >= 0.0);
    }

    #[test]
    fn draft_rng_clone_does_not_change_plain_target_sample_sequence() {
        let target_config = SamplerConfig {
            temperature: 1.0,
            top_k: 64,
            top_p: 0.95,
        };
        let draft_config = SamplerConfig {
            temperature: 0.5,
            top_k: 64,
            top_p: 1.0,
        };
        let logits = (0..128)
            .map(|index| -((index as f32) / 12.0))
            .collect::<Vec<_>>();
        let mut target = Sampler::new(target_config, 42).unwrap();
        let mut plain = Sampler::new(target_config, 42).unwrap();

        for _ in 0..8 {
            let mut draft = target.clone();
            draft.set_config(draft_config).unwrap();
            let q = draft.distribution(&logits).unwrap();
            let _proposal = draft.sample_distribution(&q).unwrap();
            assert_eq!(
                target.sample(&logits).unwrap(),
                plain.sample(&logits).unwrap(),
                "draft draws must not advance or replace target samples"
            );
        }
    }
}
