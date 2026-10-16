use std::path::PathBuf;

use kaplumba_engine::tokenizer::GemmaTokenizer;

fn model_dir() -> PathBuf {
    std::env::var_os("KAPLUMBA_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                .join(".kaplumba/models/Gxma-repacked")
        })
}

#[test]
fn timed_decode_fixtures_reach_the_exact_requested_kv_lengths() {
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../spec/decode-boost-30pct/evidence/fixtures");
    let tokenizer = GemmaTokenizer::from_model_dir(&model_dir()).expect("load target tokenizer");
    for (name, prompt_tokens, measured_kv) in [
        ("short-511.txt", 511usize, 512usize),
        ("long-16383.txt", 16_383usize, 16_384usize),
    ] {
        let prompt =
            std::fs::read_to_string(fixture_dir.join(name)).expect("read frozen context fixture");
        let prompt_ids = tokenizer
            .encode_prompt(&prompt)
            .expect("encode context fixture");
        assert_eq!(
            prompt_ids.len(),
            prompt_tokens,
            "{name} prompt token count changed"
        );
        assert_eq!(
            prompt_ids.len() + 1,
            measured_kv,
            "one decode forward must reach requested KV length before timed sample"
        );
    }
}
