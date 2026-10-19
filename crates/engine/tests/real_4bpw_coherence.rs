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

fn required_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} is required")))
}

fn corpus(tokenizer: &GemmaTokenizer) -> Vec<(String, Vec<u32>)> {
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
        let (layer_taps, raw_logits, capped_logits) = model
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
