//! Attach as a child module of model.rs in a disposable worktree only.
use super::*;
use crate::{
    chat::ChatSession,
    sampler::{Sampler, SamplerConfig},
    tokenizer::GemmaTokenizer,
};
use kaplumba_kernels::linear::{GEMM_MMA_VARIANT_K4_32X64_4SG, force_gemm_mma_variant};
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};

fn observe(phase: &str) -> Value {
    let run = |cmd: &str, args: &[&str]| {
        let out = std::process::Command::new(cmd).args(args).output().unwrap();
        assert!(out.status.success(), "observation {cmd}");
        String::from_utf8(out.stdout).unwrap()
    };
    json!({"phase":phase,"page_size":run("sysctl", &["-n","hw.pagesize"]),
        "pressure":run("sysctl", &["-n","kern.memorystatus_vm_pressure_level"]),
        "swap":run("sysctl", &["-n","vm.swapusage"]),"vm_stat":run("vm_stat", &[])})
}

fn lock_ledger(model: &TextModel) -> Value {
    let report = model._checkpoint_weights.as_ref().unwrap().mlock_summary();
    json!({"eligible":report.eligible_page_bytes,"requested":report.requested_page_bytes,
        "locked":report.locked_page_bytes,"failed":report.failed_page_bytes,
        "evictable":report.evictable_page_bytes,"failure":report.failure})
}

fn load() -> (TextModel, GemmaTokenizer, Vec<Value>) {
    let path = PathBuf::from(std::env::var_os("KAPLUMBA_TEST_MODEL").unwrap());
    let mut observations = vec![observe("before_load")];
    let tok = GemmaTokenizer::from_model_dir(&path).unwrap();
    let model = TextModel::load_from_dir_with_force_load(&path, true).unwrap();
    observations.push(observe("after_load"));
    eprintln!("PF_LOCK {}", lock_ledger(&model));
    (model, tok, observations)
}

fn write_report(value: &Value) {
    std::fs::write(
        std::env::var_os("KAPLUMBA_PREFLIGHT_OUT").unwrap(),
        serde_json::to_vec_pretty(value).unwrap(),
    )
    .unwrap();
}

fn set_aliases(model: &mut TextModel, enabled: bool) {
    model.reset_caches().unwrap(); // also drains queued GPU work
    model.ensure_scratch(1024).unwrap();
    let s = &mut model.scratch;
    if enabled {
        s.q = s.gate.clone();
        s.attended = s.up.clone();
        if std::env::var_os("KAPLUMBA_PREFLIGHT_UNSAFE_ALIAS").is_some() {
            // Actual unsafe GPU input/output overlap, not fabricated evidence.
            s.up = s.gate.clone();
        }
    } else if s.q.contents() == s.gate.contents() {
        let device = system_device().unwrap();
        s.q = device.new_buffer(
            1024 * 16384 * 2,
            metal::MTLResourceOptions::StorageModeShared,
        );
        s.attended = device.new_buffer(
            1024 * 16384 * 2,
            metal::MTLResourceOptions::StorageModeShared,
        );
    }
    if enabled {
        assert_eq!(s.q.contents(), s.gate.contents());
    }
    eprintln!(
        "PF_SCRATCH aliases={enabled} bytes={} q={} gate={} attended={} up={}",
        s.resident_bytes(),
        s.q.contents() as usize,
        s.gate.contents() as usize,
        s.attended.contents() as usize,
        s.up.contents() as usize
    );
}

fn prompt_ids(tok: &GemmaTokenizer, count: usize) -> Vec<u32> {
    let text =
        "Explain why the sky appears blue and how sunlight scatters. ".repeat(count.div_ceil(8));
    let mut ids = tok.encode_prompt(&text).unwrap();
    assert!(ids.len() >= count);
    ids.truncate(count);
    ids
}

fn trace(model: &mut TextModel, ids: &[u32]) -> (Vec<Vec<u16>>, Vec<u32>, f64) {
    model.reset_caches().unwrap();
    let mut sampler = Sampler::new(SamplerConfig::default(), 314159).unwrap();
    let mut rows = Vec::new();
    let mut generated = Vec::new();
    let start = Instant::now();
    let mut logits = model
        .forward_buffer(ids, &(0..ids.len() as u32).collect::<Vec<_>>())
        .unwrap();
    for step in 0..5 {
        rows.push(logits.clone());
        let floats = logits
            .iter()
            .map(|&v| half::f16::from_bits(v).to_f32())
            .collect::<Vec<_>>();
        let id = sampler.sample(&floats).unwrap();
        generated.push(id);
        if step < 4 {
            logits = model
                .forward_buffer(&[id], &[(ids.len() + step) as u32])
                .unwrap();
        }
    }
    (rows, generated, start.elapsed().as_secs_f64())
}

fn chat(model: &mut TextModel, tok: &GemmaTokenizer, text: &str, max_new: usize) -> Value {
    let mut session = ChatSession::new(
        model,
        tok,
        SamplerConfig::default(),
        314159,
        max_new,
        vec![],
        20_000,
    )
    .unwrap();
    let start = Instant::now();
    let mut visible_ms = None;
    let out = session
        .turn_controlled(
            text,
            || false,
            |chunk| {
                if !chunk.is_empty() && visible_ms.is_none() {
                    visible_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                }
                Ok(())
            },
        )
        .unwrap();
    json!({"ids":out.generated_token_ids,"reply":out.reply,"visible_ms":visible_ms,
        "ttft_ms":out.stats.ttft_ms,"decode_tok_s":out.stats.decode_tok_s,
        "prefill_tokens":out.stats.prefill_tokens,"generated_tokens":out.stats.generated_tokens})
}

fn assert_rows(a: &[Vec<u16>], b: &[Vec<u16>], label: &str) {
    assert_eq!(a.len(), b.len());
    for (step, (a, b)) in a.iter().zip(b).enumerate() {
        let differing = a.iter().zip(b).filter(|(a, b)| a != b).count();
        assert_eq!(a.len(), b.len());
        assert_eq!(
            differing, 0,
            "{label}: final FP16 logits differ at row {step}"
        );
    }
}

#[test]
#[ignore = "one real checkpoint; scripts/gpuq only"]
fn alias_screen() {
    force_gemm_mma_variant(GEMM_MMA_VARIANT_K4_32X64_4SG);
    let (mut model, tok, mut observations) = load();
    let mut results = Vec::new();
    for count in [6, 1024] {
        let ids = prompt_ids(&tok, count);
        set_aliases(&mut model, false);
        let a = trace(&mut model, &ids);
        let ca = chat(
            &mut model,
            &tok,
            "Explain Rayleigh scattering in simple terms.",
            8,
        );
        let before = model.scratch_resident_bytes();
        set_aliases(&mut model, true);
        let after = model.scratch_resident_bytes();
        let b = trace(&mut model, &ids);
        assert_rows(&a.0, &b.0, "alias versus baseline");
        assert_eq!(a.1, b.1, "same-seed sampled IDs");
        let cb = chat(
            &mut model,
            &tok,
            "Explain Rayleigh scattering in simple terms.",
            8,
        );
        assert_eq!(ca["ids"], cb["ids"], "ordinary seeded chat IDs");
        assert_eq!(ca["reply"], cb["reply"]);
        set_aliases(&mut model, false);
        let a2 = trace(&mut model, &ids);
        assert_rows(&a.0, &a2.0, "restored baseline");
        assert_eq!(a.1, a2.1);
        results.push(json!({"query_tokens":count,"baseline_seconds":a.2,
            "alias_seconds":b.2,"restored_seconds":a2.2,"rows_compared":a.0.len(),
            "logits_per_row":a.0[0].len(),"different_bits":0,"ids":a.1,
            "scratch_before":before,"scratch_after":after,"chat_baseline":ca,"chat_alias":cb}));
        observations.push(observe(&format!("after_query_{count}")));
    }
    write_report(
        &json!({"kind":"PF2 alias feasibility","locks":lock_ledger(&model),
        "results":results,"observations":observations}),
    );
}
