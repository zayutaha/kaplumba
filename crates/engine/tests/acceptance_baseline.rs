use serde_json::Value;

const CORPUS: &str = include_str!("../fixtures/4bpw_acceptance_corpus.json");
const BASELINE: &str = include_str!("../fixtures/4bpw_checkpoint_baseline.json");
const EVIDENCE_SCHEMA: &str = include_str!("../fixtures/4bpw_evidence_schema.json");

fn fnv1a64_u32le(values: impl IntoIterator<Item = u32>) -> String {
    let mut hash = 0xcbf29ce484222325_u64;
    for value in values {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("{hash:016x}")
}

fn corpus_prompt_hash(value: &str) -> String {
    fnv1a64_u32le(value.chars().map(u32::from))
}

fn deterministic_context_ids(length: usize) -> Vec<u32> {
    (0..length).map(|index| (index % 251 + 1) as u32).collect()
}

fn evidence_is_valid(record: &Value, schema: &Value) -> bool {
    let Some(record) = record.as_object() else {
        return false;
    };
    let Some(required) = schema.get("required").and_then(Value::as_array) else {
        return false;
    };
    if !required
        .iter()
        .filter_map(Value::as_str)
        .all(|field| record.contains_key(field))
    {
        return false;
    }
    ["metrics_required", "telemetry_required"]
        .into_iter()
        .all(|list_name| {
            let Some(names) = schema.get(list_name).and_then(Value::as_array) else {
                return false;
            };
            let Some(section) = record.get(list_name.trim_end_matches("_required")) else {
                return false;
            };
            let Some(section) = section.as_object() else {
                return false;
            };
            names
                .iter()
                .filter_map(Value::as_str)
                .all(|name| section.contains_key(name))
        })
}

#[test]
fn acceptance_corpus_has_stable_prompt_ids_and_sampling_settings() {
    let corpus: Value = serde_json::from_str(CORPUS).expect("corpus JSON");
    assert_eq!(corpus["version"], 1);
    assert_eq!(corpus["sampler"]["temperature"], 1.0);
    assert_eq!(corpus["sampler"]["top_k"], 64);
    assert_eq!(corpus["sampler"]["top_p"], 0.95);
    assert_eq!(corpus["sampler"]["seed"], 20261019);

    let prompts = corpus["prompts"].as_array().expect("prompt list");
    assert!(prompts.len() >= 8);
    let mut ids = std::collections::BTreeSet::new();
    for prompt in prompts {
        let id = prompt["id"].as_str().expect("prompt id");
        let text = prompt["text"].as_str().expect("prompt text");
        assert!(!text.is_empty(), "empty prompt {id}");
        assert!(ids.insert(id), "duplicate prompt id {id}");
        assert_eq!(
            corpus_prompt_hash(text),
            prompt["fnv1a64_u32le"].as_str().expect("prompt hash"),
            "prompt hash changed for {id}"
        );
    }
}

#[test]
fn context_boundary_inputs_have_exact_token_counts_and_stable_hashes() {
    let corpus: Value = serde_json::from_str(CORPUS).expect("corpus JSON");
    let boundaries = corpus["context_boundaries"]
        .as_array()
        .expect("context boundaries");
    assert_eq!(boundaries.len(), 4);
    for boundary in boundaries {
        let count = boundary["tokens"].as_u64().expect("token count") as usize;
        let ids = deterministic_context_ids(count);
        assert_eq!(ids.len(), count);
        assert_eq!(
            fnv1a64_u32le(ids.iter().copied()),
            boundary["token_ids_fnv1a64_u32le"]
                .as_str()
                .expect("token ID hash"),
            "synthetic context boundary changed at {count} tokens"
        );
    }
}

#[test]
fn baseline_records_both_checkpoint_metadata_identities_and_payload_sizes() {
    let baseline: Value = serde_json::from_str(BASELINE).expect("baseline JSON");
    assert_eq!(baseline["source"]["directory"], "Gxma-4-bit-split");
    assert_eq!(
        baseline["repacked"]["directory"],
        "Gxma-4-bit-split-repacked"
    );
    assert_eq!(baseline["source"]["layout"], "rowmajor");
    assert_eq!(baseline["repacked"]["layout"], "colmajor");
    assert_eq!(
        baseline["source"]["files"]["model.safetensors.index.json"]["sha256"],
        baseline["repacked"]["files"]["model.safetensors.index.json"]["sha256"]
    );
    for checkpoint in ["source", "repacked"] {
        let files = baseline[checkpoint]["files"]
            .as_object()
            .expect("checkpoint file map");
        assert!(files.contains_key("model-text-00001-of-00002.safetensors"));
        assert!(files.contains_key("model-text-00002-of-00002.safetensors"));
        assert!(files.contains_key("model-head.safetensors"));
        assert!(files.contains_key("model-embed.safetensors"));
    }
}

#[test]
fn evidence_record_requires_routes_sampler_metrics_and_telemetry() {
    let schema: Value = serde_json::from_str(EVIDENCE_SCHEMA).expect("evidence schema");
    let valid = serde_json::json!({
        "schema_version": 1,
        "checkpoint": "Gxma-4-bit-split-repacked",
        "binary_commit": "test-commit",
        "platform": {"os_build": "fixture", "hardware": "M4 Pro 24 GiB"},
        "prompt_id": "greeting",
        "sampler": {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "seed": 20261019},
        "route_ids": ["linear_gemv_ishizuki_k4_colmajor_contig4"],
        "metrics": {
            "source_logit_rms": 0.0,
            "source_logit_max_abs": 0.0,
            "first_divergent_layer": null,
            "non_finite_count": 0,
            "ttft_ms": 0.0,
            "prefill_tokens_per_second": 0.0,
            "decode_tokens_per_second": 0.0
        },
        "telemetry": {
            "phys_footprint_peak_bytes": 0,
            "system_swap_before_bytes": 0,
            "system_swap_after_bytes": 0,
            "process_swapouts": 0,
            "memory_pressure_level": 1,
            "top_unused_bytes": 0,
            "wired_bytes": 0,
            "model_file_pageins_bytes_per_second": 0,
            "kv_capacity_bytes": 0,
            "locked_layer_bytes": 0,
            "locked_head_bytes": 0,
            "evictable_bytes": 0
        },
        "token_ids_fnv1a64_u32le": "cbf29ce484222325",
        "output": "fixture"
    });
    assert!(evidence_is_valid(&valid, &schema));

    let invalid = serde_json::json!({"schema_version": 1, "checkpoint": "x"});
    assert!(!evidence_is_valid(&invalid, &schema));

    let mut missing_metric = valid.clone();
    missing_metric["metrics"]
        .as_object_mut()
        .expect("metrics object")
        .remove("non_finite_count");
    assert!(!evidence_is_valid(&missing_metric, &schema));
}
