//! Regression checks for hot/cold weight placement and unique backing counts.

use kaplumba_engine::metal::MetalContext;
use kaplumba_engine::model::TextModel;
use kaplumba_engine::safetensors;
use kaplumba_engine::weights::{TextWeights, WeightResidencyPlan, selected_pin_page_bytes};

const EMBED: &str = "model.language_model.embed_tokens.weight";
const HEAD: &str = "lm_head.trellis";
const LAYER_Q: &str = "model.language_model.layers.0.self_attn.q_proj.trellis";
const LAYER_DOWN: &str = "model.language_model.layers.30.mlp.down_proj.trellis";
const CHILD: &str = "KAPLUMBA_RESIDENCY_CHILD";
const GXMA4_TEXT_BYTES: u64 = 18_889_725_668;
const GXMA4_HOT_PAGE_BYTES: u64 = 16_059_351_040;
const GXMA4_EMBED_BYTES: u64 = 2_818_572_288;

fn model_path() -> std::path::PathBuf {
    std::env::var_os("KAPLUMBA_TEST_MODEL")
        .expect("set KAPLUMBA_TEST_MODEL to the Gemma 4 checkpoint directory")
        .into()
}

fn load_weights() -> TextWeights {
    let root = model_path();
    let index = safetensors::read_index(&root.join("model.safetensors.index.json")).unwrap();
    let selection = safetensors::load_text_selection(&root, index).unwrap();
    TextWeights::load_dedicated(&root, &selection, MetalContext::new().unwrap(), u64::MAX).unwrap()
}

fn is_mapped(weights: &TextWeights, name: &str) -> bool {
    weights
        .tensor(name)
        .unwrap_or_else(|| panic!("{name} is missing"))
        .spans
        .is_empty()
}

#[test]
#[ignore = "requires KAPLUMBA_TEST_MODEL"]
fn hot_weights_are_mapped_and_their_pages_are_accounted() {
    let weights = load_weights();
    for name in [LAYER_Q, LAYER_DOWN, HEAD] {
        assert!(
            is_mapped(&weights, name),
            "hot tensor {name} must use its shared mapping"
        );
    }
    let root = model_path();
    let index = safetensors::read_index(&root.join("model.safetensors.index.json")).unwrap();
    let selection = safetensors::load_text_selection(&root, index).unwrap();
    let expected = selected_pin_page_bytes(
        &selection,
        WeightResidencyPlan {
            pin_layer_trellises: true,
            pin_vocabulary_head: true,
        },
    )
    .unwrap();
    let census = weights.placement_census(&[]);
    assert_eq!(census.mapped_hot_page_bytes, expected);
    assert_eq!(census.pinned_unique_bytes, weights.pinned_unique_bytes());
    assert!(census.pinned_unique_bytes <= census.mapped_hot_page_bytes);
}

#[test]
#[ignore = "requires KAPLUMBA_TEST_MODEL"]
fn embedding_is_cold_and_excluded_from_gpu_registration() {
    let weights = load_weights();
    assert!(is_mapped(&weights, EMBED));
    assert!(is_mapped(&weights, HEAD));
    let embedding = weights
        .raw_zero_copy_tensor_buffer(EMBED)
        .unwrap()
        .unwrap()
        .0;
    let census = weights.placement_census(&[&embedding]);
    assert_eq!(census.mapped_embedding_bytes, GXMA4_EMBED_BYTES);
    assert_eq!(census.pinned_unique_bytes, weights.pinned_unique_bytes());
    assert!(census.registered_unique_bytes >= census.arena_bytes);
}

#[test]
#[ignore = "requires KAPLUMBA_TEST_MODEL; reads checkpoint headers only"]
fn gxma4_checkpoint_header_census_matches_the_recorded_page_totals() {
    let root = model_path();
    let index = safetensors::read_index(&root.join("model.safetensors.index.json")).unwrap();
    let selection = safetensors::load_text_selection(&root, index).unwrap();
    assert_eq!(selection.all_bytes, 20_041_212_740);
    assert_eq!(selection.text_bytes, GXMA4_TEXT_BYTES);
    assert_eq!(
        selected_pin_page_bytes(
            &selection,
            WeightResidencyPlan {
                pin_layer_trellises: true,
                pin_vocabulary_head: true,
            },
        )
        .unwrap(),
        GXMA4_HOT_PAGE_BYTES,
    );
}

#[test]
#[ignore = "requires KAPLUMBA_TEST_MODEL"]
fn resident_weights_escape_hatch_puts_everything_in_the_arena() {
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "child_resident_weights_are_in_the_arena",
        ])
        .env(CHILD, "1")
        .env("KAPLUMBA_RESIDENT_WEIGHTS", "1")
        .status()
        .expect("failed to re-exec the test binary");
    assert!(status.success(), "escape-hatch child test failed");
}

#[test]
fn child_resident_weights_are_in_the_arena() {
    if std::env::var(CHILD).is_err() {
        return;
    }
    let weights = load_weights();
    for name in [EMBED, HEAD, LAYER_Q] {
        assert!(
            !is_mapped(&weights, name),
            "{name} is still mapped with resident override"
        );
    }
}

#[test]
#[ignore = "loads one model; requires gpuq and KAPLUMBA_TEST_MODEL"]
fn model_census_matches_the_gxma4_checkpoint_and_allocation_report() {
    let mut model = TextModel::load_from_dir_with_force_load(&model_path(), true).unwrap();
    let census = model.weight_placement_census().unwrap();
    let (reported_weights, _, _) = model.allocation_breakdown();
    assert_eq!(census.selected_text_bytes, GXMA4_TEXT_BYTES);
    assert_eq!(census.mapped_embedding_bytes, GXMA4_EMBED_BYTES);
    assert_eq!(census.mapped_hot_page_bytes, GXMA4_HOT_PAGE_BYTES);
    assert!(census.pinned_unique_bytes <= GXMA4_HOT_PAGE_BYTES);
    assert_eq!(
        census.mapped_hot_page_bytes + census.mapped_cold_page_bytes
            - census.mapped_hot_cold_overlap_bytes,
        census.mapped_tensor_page_bytes,
    );
    assert_eq!(census.registered_unique_bytes, reported_weights);
    assert_eq!(census.residency_bytes, reported_weights);
    assert_eq!(
        census.registered_unique_bytes,
        census.arena_bytes + GXMA4_HOT_PAGE_BYTES,
        "the sparse embedding must not enter model GPU residency"
    );
    assert!(census.copied_payload_bytes <= census.arena_bytes);
    assert!(census.arena_bytes > 0);
    model.reset_caches().unwrap();
    model.warmup_decode().unwrap();
    model.reset_caches().unwrap();
    assert_eq!(
        model
            .weight_placement_census()
            .unwrap()
            .registered_unique_bytes,
        census.registered_unique_bytes,
        "warmup/reset must preserve mapped hot/cold placement"
    );
}
