//! Long-context greedy target equivalence across pipelined and serial paths.
//!
//! The model run is ignored by default; run only through `scripts/gpuq try --`
//! after the repository's 14 GiB model-load gate permits it.

use std::path::PathBuf;

use kaplumba_engine::generate::{GenerationConfig, generate_gpu};
use kaplumba_engine::model::TextModel;
use kaplumba_engine::sampler::SamplerConfig;
use kaplumba_engine::tokenizer::GemmaTokenizer;

fn target_dir() -> PathBuf {
    std::env::var_os("KAPLUMBA_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                .join(".kaplumba/models/Gxma-repacked")
        })
}

fn set_no_pipeline(enabled: bool) {
    if enabled {
        // SAFETY: this ignored integration test is the only test in its process
        // and sets the variable only between synchronous generation calls.
        unsafe { std::env::set_var("KAPLUMBA_NO_PIPELINE", "1") };
    } else {
        // SAFETY: see the note above; no generation call is active here.
        unsafe { std::env::remove_var("KAPLUMBA_NO_PIPELINE") };
    }
}

#[test]
#[ignore = "loads the target and runs both 8k greedy decode paths"]
fn pipeline_divergence_is_reproducible_on_frozen_8k_prompt() {
    let model_dir = target_dir();
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../spec/native-mtp-decode-30pct/evidence/fixtures/prose-8192.txt");
    let prompt = std::fs::read_to_string(&fixture).expect("frozen 8k prose fixture");
    let tokenizer = GemmaTokenizer::from_model_dir(&model_dir).expect("target tokenizer");
    let prompt_ids = tokenizer.encode_prompt(&prompt).expect("tokenize fixture");
    assert_eq!(prompt_ids.len(), 8192, "frozen prompt token count changed");

    let mut model = TextModel::load_from_dir(&model_dir).expect("target model");
    let config = GenerationConfig {
        max_new_tokens: 40,
        eos_ids: Vec::new(),
        sampler: SamplerConfig {
            temperature: 0.0,
            top_k: 64,
            top_p: 0.95,
        },
        seed: 42,
        ..GenerationConfig::default()
    };

    let original = std::env::var_os("KAPLUMBA_NO_PIPELINE");
    set_no_pipeline(false);
    let pipelined = generate_gpu(&mut model, &tokenizer, &prompt, &config, |_| Ok(()))
        .expect("pipelined decode");
    set_no_pipeline(true);
    let serial =
        generate_gpu(&mut model, &tokenizer, &prompt, &config, |_| Ok(())).expect("serial decode");
    match original {
        Some(value) => {
            // SAFETY: generation has completed and this test owns its process env.
            unsafe { std::env::set_var("KAPLUMBA_NO_PIPELINE", value) };
        }
        None => set_no_pipeline(false),
    }

    assert_eq!(pipelined.generated_ids.len(), 40);
    assert_eq!(serial.generated_ids.len(), 40);
    let first_mismatch = pipelined
        .generated_ids
        .iter()
        .zip(&serial.generated_ids)
        .position(|(left, right)| left != right);
    eprintln!(
        "pipeline_serial prompt_tokens={} pipelined={:?} serial={:?} first_mismatch={first_mismatch:?}",
        prompt_ids.len(),
        pipelined.generated_ids,
        serial.generated_ids,
    );
    assert_eq!(
        first_mismatch,
        Some(32),
        "the known pipeline divergence moved or disappeared"
    );
    assert_eq!(pipelined.generated_ids[32], 600);
    assert_eq!(serial.generated_ids[32], 532);
}
