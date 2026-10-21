use std::path::PathBuf;

use kaplumba_engine::chat::{
    fits_in_context, render_first_turn, render_first_turn_with_system, render_next_turn,
};
use kaplumba_engine::tokenizer::GemmaTokenizer;

fn tokenizer() -> GemmaTokenizer {
    let path = std::env::var_os("KAPLUMBA_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                "/Users/zayaantaha/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020",
            )
        });
    GemmaTokenizer::from_model_dir(&path).expect("checkpoint tokenizer should load")
}

fn token_digest(ids: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    blake3::hash(&bytes).to_hex().to_string()
}

#[test]
#[ignore = "requires KAPLUMBA_TEST_MODEL; tokenizer only, no model/GPU load"]
fn rendered_chat_fixtures_are_frozen_across_the_32_row_boundary() {
    let tokenizer = tokenizer();
    // Each fixture is a literal, tokenizer-confirmed user message. The hashes
    // cover the complete ordered token IDs (serialized little-endian u32).
    let fixtures = [
        (
            15usize,
            28usize,
            "d9725e17832c7eb22f3d56f25c957ec20a829f4b21b3fdd98e62e2104714d1e7",
            29usize,
            "a7085495552567d24ee52df3eb8f7608bb6c764fd24c90eb2e06748cfa131e41",
            36usize,
            "8b68f1811236b4cdaa2907076379a64c9e5487e90c65313f383c226d88c3b041",
        ),
        (
            20,
            33,
            "e9b96b043e2dee2ec250f5c108335165f757394d2c717d941dc222260a7476d6",
            34,
            "037cdfcee58337d61f24bd4f86bb70e6cf87f9816b775042fd936ffb8dc59cf8",
            41,
            "3d91718d80e4516821500fcba9daf5b6fd4f32b345545b863e0cf2d1aa5694c4",
        ),
        (
            25,
            38,
            "b68394abe46111b1bc6b72375cbaacd67953c253b2929333cc16487f2108768b",
            39,
            "f9d345fa86307cc8726b713f28b365b0146ae18038ea3ae8b3a899dd82ebd10b",
            46,
            "518215a1c158eb90e2dc1590604a476f06f89d2fad901eee06029f2ebf1eab31",
        ),
        (
            30,
            43,
            "61328c9318bdd55eb6e103f8be31f3ae62e85592a616c6e58807714c2b4f4010",
            44,
            "5e50b7339d611ecd7e223f58887d7b66d2d5e02d32e8359ec16347dd5ce90564",
            51,
            "a4a8a49d6caa4e510da03f8b52f6c3045637020e0424a0ceb45f9e4ee43525ac",
        ),
    ];

    for (content_count, first_rows, first_hash, next_rows, next_hash, system_rows, system_hash) in
        fixtures
    {
        let text = vec!["hello"; content_count].join(" ");
        assert_eq!(tokenizer.encode_text(&text).unwrap().len(), content_count);

        let first = render_first_turn(&tokenizer, &text).unwrap();
        let next = render_next_turn(&tokenizer, &text).unwrap();
        let system = render_first_turn_with_system(&tokenizer, Some("Be concise."), &text).unwrap();
        assert_eq!(first.len(), first_rows);
        assert_eq!(token_digest(&first), first_hash);
        assert_eq!(next.len(), next_rows);
        assert_eq!(
            next[0], 106,
            "next-turn delta must close the prior assistant turn"
        );
        assert_eq!(token_digest(&next), next_hash);
        assert_eq!(system.len(), system_rows);
        assert_eq!(token_digest(&system), system_hash);

        // The same complete next-turn delta fits exactly at the context limit;
        // advancing the starting cache by one token must reject it.
        let used = 32_768 - next.len() - 1;
        assert!(fits_in_context(used, next.len(), 1, 32_768).is_ok());
        assert!(fits_in_context(used + 1, next.len(), 1, 32_768).is_err());
    }
}
