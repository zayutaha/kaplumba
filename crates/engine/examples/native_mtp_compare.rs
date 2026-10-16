//! Compare the native Gemma MTP round against plain production decode.
//!
//! Run through `scripts/gpuq try --` because this loads the target and the
//! assistant into the single GPU process.

use std::path::PathBuf;
use std::time::Instant;

use kaplumba_engine::drafter::DrafterWeights;
use kaplumba_engine::drafter_model::DrafterModel;
use kaplumba_engine::generate::{GenerationConfig, generate_gpu};
use kaplumba_engine::model::TextModel;
use kaplumba_engine::mtp::{NativeMtpConfig, generate_native_mtp};
use kaplumba_engine::sampler::SamplerConfig;
use kaplumba_engine::tokenizer::GemmaTokenizer;
use metal::Device;

struct Args {
    target: PathBuf,
    drafter: PathBuf,
    prompt: String,
    proposals: usize,
    max_new_tokens: usize,
    temperature: f32,
    draft_temperature: f32,
    draft_top_k: usize,
    draft_top_p: f32,
    seed: u64,
}

fn args() -> Args {
    let mut target = PathBuf::new();
    let mut drafter = PathBuf::new();
    let mut prompt = "Explain how a ring buffer works in Rust.".to_string();
    let mut proposals = 3;
    let mut max_new_tokens = 128;
    let mut temperature = 0.0;
    let mut draft_temperature = 1.0;
    let mut draft_top_k = 64;
    let mut draft_top_p = 0.95;
    let mut seed = 42;
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--target" => {
                target = argv.get(i + 1).map(PathBuf::from).unwrap_or_default();
                i += 2;
            }
            "--drafter" => {
                drafter = argv.get(i + 1).map(PathBuf::from).unwrap_or_default();
                i += 2;
            }
            "--prompt" => {
                prompt = argv.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "--prompt-file" => {
                let path = argv.get(i + 1).expect("--prompt-file needs a path");
                prompt = std::fs::read_to_string(path).expect("read prompt file");
                i += 2;
            }
            "--proposals" => {
                proposals = argv[i + 1].parse().expect("invalid --proposals");
                i += 2;
            }
            "--max-new-tokens" => {
                max_new_tokens = argv[i + 1].parse().expect("invalid --max-new-tokens");
                i += 2;
            }
            "--temperature" => {
                temperature = argv[i + 1].parse().expect("invalid --temperature");
                i += 2;
            }
            "--draft-temperature" => {
                draft_temperature = argv[i + 1].parse().expect("invalid --draft-temperature");
                i += 2;
            }
            "--draft-top-p" => {
                draft_top_p = argv[i + 1].parse().expect("invalid --draft-top-p");
                i += 2;
            }
            "--draft-top-k" => {
                draft_top_k = argv[i + 1].parse().expect("invalid --draft-top-k");
                i += 2;
            }
            "--seed" => {
                seed = argv[i + 1].parse().expect("invalid --seed");
                i += 2;
            }
            _ => i += 1,
        }
    }
    if target.as_os_str().is_empty() {
        target = PathBuf::from(std::env::var("HOME").expect("HOME"))
            .join(".kaplumba/models/Gxma-repacked");
    }
    if drafter.as_os_str().is_empty() {
        drafter = PathBuf::from(std::env::var("HOME").expect("HOME"))
            .join(".omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit");
    }
    Args {
        target,
        drafter,
        prompt,
        proposals,
        max_new_tokens,
        temperature,
        draft_temperature,
        draft_top_k,
        draft_top_p,
        seed,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = args();
    let tokenizer = GemmaTokenizer::from_model_dir(&args.target)?;
    let prompt_ids = tokenizer.encode_prompt(&args.prompt)?;
    let sampler = SamplerConfig {
        temperature: args.temperature,
        top_k: 64,
        top_p: 0.95,
    };
    let config = GenerationConfig {
        max_new_tokens: args.max_new_tokens,
        sampler,
        seed: args.seed,
        ..GenerationConfig::default()
    };

    eprintln!("loading target {}", args.target.display());
    let load_started = Instant::now();
    let mut target = TextModel::load_from_dir(&args.target)?;
    eprintln!(
        "target loaded in {:.1}s",
        load_started.elapsed().as_secs_f64()
    );

    let baseline_started = Instant::now();
    let baseline = generate_gpu(&mut target, &tokenizer, &args.prompt, &config, |_| Ok(()))?;
    let baseline_elapsed = baseline_started.elapsed();
    println!(
        "plain generated={} eos={} elapsed_ms={:.3} decode_tok_s={:.3}",
        baseline.generated_ids.len(),
        baseline.stopped_on_eos,
        baseline_elapsed.as_secs_f64() * 1000.0,
        baseline.generated_ids.len() as f64 / baseline_elapsed.as_secs_f64()
    );

    let device = Device::system_default().ok_or("Metal device unavailable")?;
    let weights = DrafterWeights::load(&args.drafter, &device)?;
    let drafter = DrafterModel::new(weights)?;
    let mtp_started = Instant::now();
    let result = generate_native_mtp(
        &mut target,
        &drafter,
        &prompt_ids,
        NativeMtpConfig {
            proposals: args.proposals,
            draft_temperature: args.draft_temperature,
            draft_top_k: args.draft_top_k,
            draft_top_p: args.draft_top_p,
            max_new_tokens: args.max_new_tokens,
            context_limit: config.context_limit,
            sampler,
            seed: args.seed,
        },
        &config.eos_ids,
    )?;
    let mtp_elapsed = mtp_started.elapsed();
    println!(
        "mtp generated={} rounds={} proposed={} accepted={} acceptance={:.4} verified={} elapsed_ms={:.3} tok_s={:.3}",
        result.token_ids.len(),
        result.rounds,
        result.proposed_tokens,
        result.accepted_proposals,
        result.accepted_proposals as f64 / result.proposed_tokens.max(1) as f64,
        result.verified_rows,
        mtp_elapsed.as_secs_f64() * 1000.0,
        result.token_ids.len() as f64 / mtp_elapsed.as_secs_f64()
    );
    if baseline.generated_ids != result.token_ids {
        let first_mismatch = baseline
            .generated_ids
            .iter()
            .zip(&result.token_ids)
            .position(|(plain, mtp)| plain != mtp);
        eprintln!(
            "first sampled token mismatch: index={first_mismatch:?}, plain_len={}, mtp_len={}",
            baseline.generated_ids.len(),
            result.token_ids.len()
        );
        return Err("native MTP token stream differs from plain decode".into());
    }
    println!("token stream exact: true");
    Ok(())
}
