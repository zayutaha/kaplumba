use kaplumba_engine::repack_manifest::{load_and_verify_with_cache_progress, VerificationPhase};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let root = PathBuf::from(std::env::args_os().nth(1).expect("checkpoint path"));
    let started = Instant::now();
    let mut phase = String::new();
    let result = load_and_verify_with_cache_progress(&root, |item| {
        phase = match item {
            VerificationPhase::FullHash => "full_hash",
            VerificationPhase::CacheHit => "cache_hit",
        }.to_string();
    }).expect("checkpoint verification");
    println!("phase={phase} cache_hit={} bytes_hashed={} elapsed_ms={}", result.cache_hit, result.bytes_hashed, started.elapsed().as_millis());
}
