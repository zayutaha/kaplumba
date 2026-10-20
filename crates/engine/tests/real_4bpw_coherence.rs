//! Serialized source/repack forward comparison for T6.
//!
//! This is intentionally ignored: it loads one complete checkpoint at a time
//! and should be run only through `scripts/gpuq try` after admission accepts the
//! requested context.

use half::f16;
use kaplumba_engine::model::TextModel;
use kaplumba_engine::tokenizer::GemmaTokenizer;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

struct ForwardEvidence {
    prompt: String,
    token_count: usize,
    layer_count: usize,
    layer_taps: Vec<u16>,
    raw_logits: Vec<u16>,
    capped_logits: Vec<u16>,
    routes: Vec<(String, String)>,
}

struct DecodeFrame {
    input_token: u32,
    layer_taps: Vec<u16>,
    stages: Vec<(String, Vec<u16>)>,
    raw_logits: Vec<u16>,
    capped_logits: Vec<u16>,
}

struct DecodeEvidence {
    routes: Vec<(String, String)>,
    generated_tokens: Vec<u32>,
    prefill_taps: Vec<u16>,
    prefill_stages: Vec<(String, Vec<u16>)>,
    prefill_raw_logits: Vec<u16>,
    prefill_capped_logits: Vec<u16>,
    frames: Vec<DecodeFrame>,
}

fn required_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} is required")))
}

fn diagnostic_prompt_override(value: Option<std::ffi::OsString>) -> Option<String> {
    value.map(|prompt| prompt.to_string_lossy().into_owned())
}

fn corpus(tokenizer: &GemmaTokenizer) -> Vec<(String, Vec<u32>)> {
    if let Some(prompt) =
        diagnostic_prompt_override(std::env::var_os("KAPLUMBA_T6_DIAGNOSTIC_PROMPT"))
    {
        let ids = tokenizer
            .encode_prompt(&prompt)
            .expect("encode diagnostic prompt");
        return vec![("diagnostic_prompt".to_string(), ids)];
    }

    let short = [
        ("greeting", "Hey"),
        ("factual", "Why does the Moon have phases?"),
        ("arithmetic", "What is 17 times 19? Show the calculation."),
        ("structured", "Return JSON with keys answer and confidence."),
        ("unicode", "Translate こんにちは世界 into English."),
        (
            "instruction",
            "Give three concise steps for organizing a desk.",
        ),
        (
            "multi_turn_reference",
            "The earlier answer was 12. Recheck it and explain any correction.",
        ),
    ];
    let mut result = short
        .into_iter()
        .map(|(name, text)| {
            (
                name.to_string(),
                tokenizer.encode_prompt(text).expect("encode prompt"),
            )
        })
        .collect::<Vec<_>>();

    for target in [1024usize, 2048, 8192, 16384] {
        let mut text = "Summarize the following facts clearly: ".repeat(target / 8);
        let mut ids = tokenizer.encode_prompt(&text).expect("encode long prompt");
        while ids.len() < target {
            text.push_str(&" Add one more relevant detail.".repeat(256));
            ids = tokenizer.encode_prompt(&text).expect("extend long prompt");
        }
        ids.truncate(target);
        result.push((format!("near_{target}"), ids));
    }
    result
}

fn run_checkpoint(path: &Path, prompts: &[(String, Vec<u32>)]) -> Vec<ForwardEvidence> {
    let mut model = TextModel::load_from_dir(path).expect("load checkpoint model");
    let routes = model.projection_route_ids();
    let layer_count = routes
        .iter()
        .filter(|(name, _)| name.ends_with(".q_proj"))
        .count();
    assert!(
        routes.iter().all(|(_, route)| route != "unresolved"),
        "one or more loaded projection routes did not resolve"
    );

    let mut outputs = Vec::with_capacity(prompts.len());
    for (name, ids) in prompts {
        model.reset_gpu_caches();
        let positions: Vec<u32> = (0..ids.len() as u32).collect();
        let (layer_taps, raw_logits, capped_logits, _first_layer_stages) = model
            .forward_with_layer_taps(ids, &positions)
            .unwrap_or_else(|error| panic!("{name}: diagnostic forward failed: {error}"));
        outputs.push(ForwardEvidence {
            prompt: name.clone(),
            token_count: ids.len(),
            layer_count,
            layer_taps,
            raw_logits,
            capped_logits,
            routes: routes.clone(),
        });
    }
    outputs
}

fn run_decode_checkpoint(
    path: &Path,
    prompt_ids: &[u32],
    forced_tokens: Option<&[u32]>,
    tokenizer: &GemmaTokenizer,
    max_steps: usize,
) -> DecodeEvidence {
    let mut model = TextModel::load_from_dir(path).expect("load checkpoint model");
    let routes = model.projection_route_ids();
    let positions = (0..prompt_ids.len() as u32).collect::<Vec<_>>();
    let (prefill_taps, prefill_raw_logits, mut next_logits, prefill_stages) = model
        .forward_with_layer_taps(prompt_ids, &positions)
        .expect("prefill diagnostic forward");
    let prefill_capped_logits = next_logits.clone();
    let step_count = forced_tokens.map_or(max_steps, |tokens| tokens.len().min(max_steps));
    let mut generated_tokens = Vec::with_capacity(step_count);
    let mut frames = Vec::with_capacity(step_count);

    for step in 0..step_count {
        let token = forced_tokens.map_or_else(
            || argmax_margin(&next_logits).0 as u32,
            |tokens| tokens[step],
        );
        generated_tokens.push(token);
        if tokenizer.is_special_id(token) {
            break;
        }
        let position = u32::try_from(prompt_ids.len() + step).expect("position fits u32");
        let (layer_taps, raw_logits, capped_logits, stages) = model
            .forward_with_layer_taps(&[token], &[position])
            .unwrap_or_else(|error| panic!("decode step {step} failed: {error}"));
        frames.push(DecodeFrame {
            input_token: token,
            layer_taps,
            stages,
            raw_logits,
            capped_logits: capped_logits.clone(),
        });
        next_logits = capped_logits;
    }

    DecodeEvidence {
        routes,
        generated_tokens,
        prefill_taps,
        prefill_stages,
        prefill_raw_logits,
        prefill_capped_logits,
        frames,
    }
}

fn first_differing_index(left: &[u16], right: &[u16]) -> Option<usize> {
    left.iter()
        .zip(right)
        .position(|(left, right)| left != right)
}

fn metrics(source: &[u16], repacked: &[u16]) -> (f64, f32, usize, usize) {
    assert_eq!(source.len(), repacked.len());
    let mut squared_error = 0.0f64;
    let mut squared_source = 0.0f64;
    let mut max_absolute = 0.0f32;
    let mut non_finite = 0usize;
    let mut differing = 0usize;
    for (&a, &b) in source.iter().zip(repacked) {
        let a = f16::from_bits(a).to_f32();
        let b = f16::from_bits(b).to_f32();
        if !a.is_finite() || !b.is_finite() {
            non_finite += 1;
            continue;
        }
        let delta = (a - b).abs();
        squared_error += f64::from(delta * delta);
        squared_source += f64::from(a * a);
        max_absolute = max_absolute.max(delta);
        differing += usize::from(a.to_bits() != b.to_bits());
    }
    let normalized_rms = if squared_source == 0.0 {
        if squared_error == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (squared_error / squared_source).sqrt()
    };
    (normalized_rms, max_absolute, non_finite, differing)
}

fn argmax_margin(logits: &[u16]) -> (usize, f32) {
    let mut best = (usize::MAX, f32::NEG_INFINITY);
    let mut second = f32::NEG_INFINITY;
    for (index, &bits) in logits.iter().enumerate() {
        let value = f16::from_bits(bits).to_f32();
        if value > best.1 {
            second = best.1;
            best = (index, value);
        } else if value > second {
            second = value;
        }
    }
    (best.0, best.1 - second)
}

#[test]
#[ignore = "requires source and freshly repacked 4/8 bpw checkpoints plus sole GPU access"]
fn source_greedy_decode_steps_localize_repacked_divergence() {
    let source_path = required_path("KAPLUMBA_TEST_SOURCE_MODEL");
    let repacked_path = required_path("KAPLUMBA_TEST_REPACKED_MODEL");
    let tokenizer = GemmaTokenizer::from_model_dir(&source_path).expect("load source tokenizer");
    let prompt = diagnostic_prompt_override(std::env::var_os("KAPLUMBA_T6_DIAGNOSTIC_PROMPT"))
        .unwrap_or_else(|| "Hey".to_string());
    let prompt_ids = tokenizer
        .encode_prompt(&prompt)
        .expect("encode diagnostic prompt");
    let source = run_decode_checkpoint(&source_path, &prompt_ids, None, &tokenizer, 16);
    let repacked = run_decode_checkpoint(
        &repacked_path,
        &prompt_ids,
        Some(&source.generated_tokens),
        &tokenizer,
        16,
    );

    let layer_count = source
        .routes
        .iter()
        .filter(|(name, _)| name.ends_with(".q_proj"))
        .count();
    assert!(layer_count > 0, "no decoder projection routes captured");
    let hidden = source.prefill_taps.len() / layer_count;
    assert_eq!(source.prefill_taps.len(), layer_count * hidden);
    assert_eq!(source.generated_tokens, repacked.generated_tokens);
    assert_eq!(source.frames.len(), repacked.frames.len());

    let mut violations = Vec::new();
    let mut step_records = Vec::with_capacity(source.frames.len());
    let mut first_divergent_layer = None;
    for (step, (left, right)) in source.frames.iter().zip(&repacked.frames).enumerate() {
        assert_eq!(left.input_token, right.input_token);
        assert_eq!(left.stages.len(), right.stages.len());
        let mut stage_metrics = Vec::with_capacity(left.stages.len());
        let mut first_differing_stage = None;
        for ((name, source_stage), (repacked_name, repacked_stage)) in
            left.stages.iter().zip(&right.stages)
        {
            assert_eq!(name, repacked_name);
            let (rms, max_absolute, non_finite, differing) = metrics(source_stage, repacked_stage);
            if non_finite != 0 {
                violations.push(format!(
                    "decode step {step} stage {name}: non-finite values"
                ));
            }
            if differing > 0 && first_differing_stage.is_none() {
                first_differing_stage = Some(name.clone());
            }
            stage_metrics.push(json!({
                "stage": name,
                "normalized_rms": rms,
                "max_absolute": max_absolute,
                "differing_values": differing,
                "first_differing_value": first_differing_index(source_stage, repacked_stage),
            }));
        }
        let mut layer_metrics = Vec::with_capacity(layer_count);
        let mut first_layer_this_step = None;
        for layer in 0..layer_count {
            let start = layer * hidden;
            let end = start + hidden;
            let source_tap = &left.layer_taps[start..end];
            let repacked_tap = &right.layer_taps[start..end];
            let (rms, max_absolute, non_finite, differing) = metrics(source_tap, repacked_tap);
            if non_finite != 0 {
                violations.push(format!("decode step {step} layer {layer}: non-finite tap"));
            }
            if differing > 0 && first_layer_this_step.is_none() {
                first_layer_this_step = Some(layer);
                if first_divergent_layer.is_none() {
                    first_divergent_layer = Some((step, layer));
                }
            }
            layer_metrics.push(json!({
                "layer": layer,
                "normalized_rms": rms,
                "max_absolute": max_absolute,
                "differing_values": differing,
                "first_differing_channel": first_differing_index(source_tap, repacked_tap),
            }));
        }

        let (raw_rms, raw_max, raw_non_finite, raw_differing) =
            metrics(&left.raw_logits, &right.raw_logits);
        let (capped_rms, capped_max, capped_non_finite, capped_differing) =
            metrics(&left.capped_logits, &right.capped_logits);
        if raw_non_finite + capped_non_finite != 0 {
            violations.push(format!("decode step {step}: non-finite logits"));
        }
        if capped_rms > 1e-2 || capped_max > 5e-2 {
            violations.push(format!(
                "decode step {step}: R4 logit limit exceeded (rms={capped_rms:.4e}, max={capped_max:.4e})"
            ));
        }

        let (source_next, source_margin) = argmax_margin(&left.capped_logits);
        let (repacked_next, _) = argmax_margin(&right.capped_logits);
        if source_margin >= 0.25 && source_next != repacked_next {
            violations.push(format!(
                "decode step {step}: greedy token differs with margin {source_margin:.4}"
            ));
        }
        step_records.push(json!({
            "step": step,
            "input_token": left.input_token,
            "source_next_token": source_next,
            "repacked_next_token": repacked_next,
            "source_margin": source_margin,
            "first_differing_stage": first_differing_stage,
            "stage_taps": stage_metrics,
            "first_divergent_layer": first_layer_this_step,
            "layer_taps": layer_metrics,
            "raw_logits": {
                "normalized_rms": raw_rms,
                "max_absolute": raw_max,
                "differing_values": raw_differing,
                "first_differing_token": first_differing_index(&left.raw_logits, &right.raw_logits),
            },
            "softcapped_logits": {
                "normalized_rms": capped_rms,
                "max_absolute": capped_max,
                "differing_values": capped_differing,
                "first_differing_token": first_differing_index(&left.capped_logits, &right.capped_logits),
            },
        }));
    }

    let (prefill_raw_rms, prefill_raw_max, prefill_raw_non_finite, prefill_raw_differing) =
        metrics(&source.prefill_raw_logits, &repacked.prefill_raw_logits);
    let (prefill_rms, prefill_max, prefill_non_finite, prefill_differing) = metrics(
        &source.prefill_capped_logits,
        &repacked.prefill_capped_logits,
    );
    if prefill_non_finite + prefill_raw_non_finite != 0 || prefill_rms > 1e-2 || prefill_max > 5e-2
    {
        violations.push(format!(
            "prefill: R4 finite/logit limit exceeded (non-finite={}, capped rms={prefill_rms:.4e}, capped max={prefill_max:.4e})",
            prefill_non_finite + prefill_raw_non_finite
        ));
    }
    let (prefill_token, prefill_margin) = argmax_margin(&source.prefill_capped_logits);
    let (repacked_prefill_token, _) = argmax_margin(&repacked.prefill_capped_logits);
    if prefill_margin >= 0.25 && prefill_token != repacked_prefill_token {
        violations.push("prefill: greedy token differs with sufficient margin".to_string());
    }

    let evidence = json!({
        "source_model": source_path.display().to_string(),
        "repacked_model": repacked_path.display().to_string(),
        "prompt": prompt,
        "prompt_tokens": prompt_ids.len(),
        "source_routes": source.routes,
        "repacked_routes": repacked.routes,
        "prefill_stages": source
            .prefill_stages
            .iter()
            .zip(&repacked.prefill_stages)
            .map(|((name, left), (right_name, right))| {
                assert_eq!(name, right_name);
                let (rms, max_absolute, non_finite, differing) = metrics(left, right);
                json!({
                    "stage": name,
                    "normalized_rms": rms,
                    "max_absolute": max_absolute,
                    "non_finite": non_finite,
                    "differing_values": differing,
                    "first_differing_value": first_differing_index(left, right),
                })
            })
            .collect::<Vec<_>>(),
        "source_tokens": source.generated_tokens,
        "prefill": {
            "raw_logits": {
                "normalized_rms": prefill_raw_rms,
                "max_absolute": prefill_raw_max,
                "differing_values": prefill_raw_differing,
                "first_differing_token": first_differing_index(&source.prefill_raw_logits, &repacked.prefill_raw_logits),
            },
            "normalized_rms": prefill_rms,
            "max_absolute": prefill_max,
            "differing_values": prefill_differing,
            "source_argmax": prefill_token,
            "repacked_argmax": repacked_prefill_token,
            "source_margin": prefill_margin,
        },
        "first_divergent_decode_layer": first_divergent_layer,
        "steps": step_records,
        "violations": violations,
    });
    let out = std::env::var_os("KAPLUMBA_T6_DECODE_EVIDENCE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("kaplumba-t6-decode-evidence.json"));
    std::fs::write(
        &out,
        serde_json::to_vec_pretty(&evidence).expect("serialize evidence"),
    )
    .unwrap_or_else(|error| panic!("write {}: {error}", out.display()));
    eprintln!("T6 decode comparison evidence: {}", out.display());
    assert!(
        evidence["violations"].as_array().is_some_and(Vec::is_empty),
        "source/repacked decode divergence; see {}",
        out.display()
    );
}

#[test]
#[ignore = "requires source and freshly repacked 4/8 bpw checkpoints plus a safe admitted context"]
fn source_and_repacked_layer_taps_and_logits_match_serially() {
    let source_path = required_path("KAPLUMBA_TEST_SOURCE_MODEL");
    let repacked_path = required_path("KAPLUMBA_TEST_REPACKED_MODEL");
    let tokenizer = GemmaTokenizer::from_model_dir(&source_path).expect("load source tokenizer");
    let prompts = corpus(&tokenizer);

    // Never retain both full checkpoints at once: only the compact activation
    // taps and logits survive the source run.
    let source = run_checkpoint(&source_path, &prompts);
    let repacked = run_checkpoint(&repacked_path, &prompts);
    let mut cases = Vec::with_capacity(prompts.len());

    for (source, repacked) in source.iter().zip(&repacked) {
        assert_eq!(source.prompt, repacked.prompt);
        assert_eq!(source.token_count, repacked.token_count);
        assert_eq!(source.layer_count, repacked.layer_count);
        let hidden = source.layer_taps.len() / source.layer_count;
        assert_eq!(source.layer_taps.len(), repacked.layer_taps.len());
        let mut layer_metrics = Vec::with_capacity(source.layer_count);
        let mut first_divergent_layer = None;
        for layer in 0..source.layer_count {
            let start = layer * hidden;
            let end = start + hidden;
            let left = &source.layer_taps[start..end];
            let right = &repacked.layer_taps[start..end];
            let (normalized_rms, max_absolute, non_finite, differing) = metrics(left, right);
            assert_eq!(
                non_finite, 0,
                "{} layer {layer}: non-finite tap",
                source.prompt
            );
            if differing > 0 && first_divergent_layer.is_none() {
                first_divergent_layer = Some(layer);
            }
            layer_metrics.push(json!({
                "layer": layer,
                "normalized_rms": normalized_rms,
                "max_absolute": max_absolute,
                "differing_values": differing,
            }));
        }

        let (raw_rms, raw_max, raw_non_finite, raw_differing) =
            metrics(&source.raw_logits, &repacked.raw_logits);
        let (capped_rms, capped_max, capped_non_finite, capped_differing) =
            metrics(&source.capped_logits, &repacked.capped_logits);
        assert_eq!(
            raw_non_finite + capped_non_finite,
            0,
            "{}: non-finite logits",
            source.prompt
        );
        assert!(
            capped_rms <= 1e-2 && capped_max <= 5e-2,
            "{}: softcapped logits exceed R4: normalized RMS={capped_rms:.4e}, max={capped_max:.4e}; first divergent layer={first_divergent_layer:?}",
            source.prompt
        );
        let (source_token, source_margin) = argmax_margin(&source.capped_logits);
        let (repacked_token, _) = argmax_margin(&repacked.capped_logits);
        if source_margin >= 0.25 {
            assert_eq!(
                source_token, repacked_token,
                "{}: greedy token differs",
                source.prompt
            );
        }

        cases.push(json!({
            "prompt": source.prompt,
            "query_count": source.token_count,
            "first_divergent_layer": first_divergent_layer,
            "layer_taps": layer_metrics,
            "raw_logits": {
                "normalized_rms": raw_rms,
                "max_absolute": raw_max,
                "differing_values": raw_differing,
            },
            "softcapped_logits": {
                "normalized_rms": capped_rms,
                "max_absolute": capped_max,
                "differing_values": capped_differing,
                "source_argmax": source_token,
                "repacked_argmax": repacked_token,
                "source_top1_top2_margin": source_margin,
            },
            "routes": {
                "source": source.routes,
                "repacked": repacked.routes,
            },
        }));
    }

    let evidence: Value = json!({
        "source_model": source_path.display().to_string(),
        "repacked_model": repacked_path.display().to_string(),
        "source_routes": source.first().map(|run| &run.routes),
        "repacked_routes": repacked.first().map(|run| &run.routes),
        "cases": cases,
    });
    let out = std::env::var_os("KAPLUMBA_T6_EVIDENCE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("kaplumba-t6-evidence.json"));
    std::fs::write(
        &out,
        serde_json::to_vec_pretty(&evidence).expect("serialize evidence"),
    )
    .unwrap_or_else(|error| panic!("write {}: {error}", out.display()));
    eprintln!("T6 serialized comparison evidence: {}", out.display());
}

#[test]
fn diagnostic_prompt_override_preserves_exact_prompt_and_default() {
    assert_eq!(diagnostic_prompt_override(None), None);
    assert_eq!(
        diagnostic_prompt_override(Some("sky is blue?".into())),
        Some("sky is blue?".to_string())
    );
}
