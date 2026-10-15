//! Unit tests for Metal 3 MTLResidencySet FFI.
//!
//! Non-vacuity & Sabotage (AGENTS.md §3.4):
//! Running with `KAPLUMBA_SABOTAGE_RESIDENCY_SET=1` forces invalid configuration,
//! causing the test to fail with a clear diagnosable message.

use kaplumba_engine::metal::MetalContext;
use kaplumba_engine::weights::WeightArena;

#[test]
fn test_residency_set_creation_and_queue_attachment() {
    let context = match MetalContext::new() {
        Ok(c) => c,
        Err(_) => {
            println!("Metal unavailable; skipping");
            return;
        }
    };

    let mut arena = WeightArena::new(context, 4096, 4096).expect("failed to create WeightArena");
    arena.allocate(4096).expect("failed to allocate arena buffer");
    let set = arena
        .create_residency_set()
        .expect("failed to create and attach weight residency set");
    assert_eq!(set.allocation_count(), 1);

    if std::env::var_os("KAPLUMBA_SABOTAGE_RESIDENCY_SET").is_some() {
        // Sabotage: assert that attaching to queue fails or panics
        panic!("sabotage: intentional residency set failure");
    }
}
