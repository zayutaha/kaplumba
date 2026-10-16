//! Export paired assistant/target distributions for low-rank calibration.
//!
//! The target supplies its own continuation. Each record binds the assistant's
//! 1024-wide final-normalized state to the target's exact top-k/top-p
//! distribution and the assistant's raw logits over their support union.
//!
//! Run only through `scripts/gpuq try --`; both checkpoints are loaded.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use half::f16;
use kaplumba_engine::drafter::DrafterWeights;
use kaplumba_engine::drafter_model::DrafterModel;
use kaplumba_engine::model::TextModel;
use kaplumba_engine::sampler::{top_k_order, Sampler, SamplerConfig};
use kaplumba_engine::tokenizer::GemmaTokenizer;
use metal::Device;

// [scaled pending-token embedding, previous target hidden, assistant
// post-projection hidden, assistant final-normalized hidden].
const FEATURE: usize = 5376 + 5376 + 5376 + 1024;
const CALIBRATION_CANDIDATE_K: usize = 256;
const MAX_CANDIDATES: usize = CALIBRATION_CANDIDATE_K * 2;
const MAGIC: &[u8; 8] = b"KCAL4\0\0\0";

struct Args {
    target: PathBuf,
    assistant: PathBuf,
    prompts: PathBuf,
    output: PathBuf,
    tokens: usize,
    seed: u64,
    train_prompts: usize,
}

fn parse_args() -> Result<Args, Box<dyn std::error::Error>> {
    let mut target = PathBuf::from(std::env::var("HOME")?).join(".kaplumba/models/Gxma-repacked");
    let mut assistant = PathBuf::from(std::env::var("HOME")?)
        .join(".omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit");
    let mut prompts = None;
    let mut output = None;
    let mut tokens = 256usize;
    let mut seed = 9137u64;
    let mut train_prompts = None;
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--target" => {
                target = PathBuf::from(&argv[i + 1]);
                i += 2;
            }
            "--assistant" => {
                assistant = PathBuf::from(&argv[i + 1]);
                i += 2;
            }
            "--prompts" => {
                prompts = Some(PathBuf::from(&argv[i + 1]));
                i += 2;
            }
            "--output" => {
                output = Some(PathBuf::from(&argv[i + 1]));
                i += 2;
            }
            "--tokens-per-prompt" => {
                tokens = argv[i + 1].parse()?;
                i += 2;
            }
            "--seed" => {
                seed = argv[i + 1].parse()?;
                i += 2;
            }
            "--train-prompts" => {
                train_prompts = Some(argv[i + 1].parse::<usize>()?);
                i += 2;
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    if tokens == 0 {
        return Err("--tokens-per-prompt must be positive".into());
    }
    let train_prompts = train_prompts.ok_or("--train-prompts is required")?;
    Ok(Args {
        target,
        assistant,
        prompts: prompts.ok_or("--prompts is required")?,
        output: output.ok_or("--output is required")?,
        tokens,
        seed,
        train_prompts,
    })
}

fn write_u32(w: &mut impl Write, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_f32(w: &mut impl Write, v: f32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    let prompt_lines = BufReader::new(File::open(&args.prompts)?)
        .lines()
        .collect::<Result<Vec<_>, _>>()?;
    let prompts = prompt_lines
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();
    if prompts.is_empty() {
        return Err("prompt file has no non-empty lines".into());
    }
    if args.train_prompts == 0 || args.train_prompts >= prompts.len() {
        return Err("--train-prompts must leave at least one prompt in each split".into());
    }

    let tokenizer = GemmaTokenizer::from_model_dir(&args.target)?;
    eprintln!("loading target {}", args.target.display());
    let mut target = TextModel::load_from_dir(&args.target)?;
    let device = Device::system_default().ok_or("Metal device unavailable")?;
    let weights = DrafterWeights::load(&args.assistant, &device)?;
    let drafter = DrafterModel::new(weights)?;
    let config = SamplerConfig {
        temperature: 1.0,
        top_k: 64,
        top_p: 0.95,
    };
    let mut out = BufWriter::new(File::create(&args.output)?);
    out.write_all(MAGIC)?;
    write_u32(&mut out, FEATURE as u32)?;
    write_u32(&mut out, target.vocab_size() as u32)?;
    write_u32(&mut out, prompts.len() as u32)?;
    write_u32(&mut out, args.train_prompts as u32)?;
    write_u32(&mut out, 0)?; // record count, patched after export
    let count_offset = 8 + 4 * 4;
    let mut records = 0u32;

    for (prompt_id, prompt) in prompts.iter().enumerate() {
        let ids = tokenizer.encode_prompt(prompt)?;
        if ids.is_empty() {
            return Err(format!("prompt {prompt_id} tokenized empty").into());
        }
        target.reset_gpu_caches();
        let positions = (0..ids.len()).map(|p| p as u32).collect::<Vec<_>>();
        let (mut previous_hidden, first_logits) = target.forward_with_hidden(&ids, &positions)?;
        let mut sampler = Sampler::new(config, args.seed.wrapping_add(prompt_id as u64))?;
        let mut pending = sampler.sample(
            &first_logits
                .iter()
                .map(|v| f16::from_bits(*v).to_f32())
                .collect::<Vec<_>>(),
        )?;
        if [1u32, 106, 50].contains(&pending) {
            eprintln!(
                "prompt {}/{} sampled EOS before first calibration row",
                prompt_id + 1,
                prompts.len()
            );
            continue;
        }
        let mut position = ids.len();
        let mut assistant_position = position - 1;
        for step_index in 0..args.tokens {
            if position >= 32768 {
                break;
            }
            let mut input = target.embedding(&[pending]);
            if input.len() != 5376 || previous_hidden.len() != 5376 {
                return Err("target/assistant hidden width mismatch".into());
            }
            input.extend_from_slice(&previous_hidden);
            let shared = target.shared_kv_views()?;
            let (assistant_step, assistant_logits) =
                drafter.forward_gpu(&input, &shared, assistant_position)?;
            if assistant_step.hidden.len() != 1024 || assistant_step.last_hidden.len() != 5376 {
                return Err("assistant feature width mismatch".into());
            }
            let (target_hidden, target_logits) =
                target.forward_with_hidden(&[pending], &[position as u32])?;
            let target_f32 = target_logits
                .iter()
                .map(|v| f16::from_bits(*v).to_f32())
                .collect::<Vec<_>>();
            let p = sampler.distribution(&target_f32)?;
            let assistant_f32 = assistant_logits
                .iter()
                .map(|v| f16::from_bits(*v).to_f32())
                .collect::<Vec<_>>();
            let mut candidates = BTreeSet::new();
            candidates.extend(
                top_k_order(&target_f32, CALIBRATION_CANDIDATE_K)
                    .into_iter()
                    .map(|id| id as u32),
            );
            candidates.extend(
                top_k_order(&assistant_f32, CALIBRATION_CANDIDATE_K)
                    .into_iter()
                    .map(|id| id as u32),
            );
            if candidates.is_empty() || candidates.len() > MAX_CANDIDATES {
                return Err(format!("invalid support union size {}", candidates.len()).into());
            }
            let sampled_next = sampler.sample(&target_f32)?;

            write_u32(&mut out, prompt_id as u32)?;
            write_u32(&mut out, step_index as u32)?;
            write_u32(&mut out, pending)?;
            write_u32(&mut out, sampled_next)?;
            for value in input
                .iter()
                .chain(&assistant_step.last_hidden)
                .chain(&assistant_step.hidden)
            {
                out.write_all(&value.to_le_bytes())?;
            }
            write_u32(&mut out, candidates.len() as u32)?;
            for token in candidates {
                write_u32(&mut out, token)?;
                write_f32(&mut out, assistant_f32[token as usize])?;
                write_f32(
                    &mut out,
                    p.iter()
                        .find(|(id, _)| *id == token)
                        .map_or(0.0, |(_, prob)| *prob),
                )?;
            }
            records = records.checked_add(1).ok_or("record count overflow")?;

            if [1u32, 106, 50].contains(&sampled_next) {
                break;
            }
            previous_hidden = target_hidden;
            pending = sampled_next;
            position += 1;
            assistant_position += 1;
        }
        eprintln!("prompt {}/{} exported", prompt_id + 1, prompts.len());
    }
    out.flush()?;
    let mut file = out.into_inner()?;
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(count_offset as u64))?;
    file.write_all(&records.to_le_bytes())?;
    file.flush()?;
    eprintln!(
        "wrote {records} paired records to {}",
        args.output.display()
    );
    Ok(())
}
