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
fn short_fixture_encodes_to_exactly_512_prompt_tokens() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../spec/decode-boost-30pct/evidence/fixtures/short-512.txt");
    let prompt = std::fs::read_to_string(fixture).expect("read frozen short fixture");
    let tokenizer = GemmaTokenizer::from_model_dir(&model_dir()).expect("load target tokenizer");
    let prompt_ids = tokenizer
        .encode_prompt(&prompt)
        .expect("encode short fixture");
    assert_eq!(prompt_ids.len(), 512, "short fixture token count changed");
}
