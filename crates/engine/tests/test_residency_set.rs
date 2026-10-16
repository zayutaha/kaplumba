//! Unit tests for Metal 3 MTLResidencySet FFI.
//!
//! Non-vacuity & Sabotage (AGENTS.md §3.4):
//! Running with `KAPLUMBA_SABOTAGE_RESIDENCY_SET=1` forces invalid configuration,
//! causing the test to fail with a clear diagnosable message.

use kaplumba_engine::metal::MetalContext;
use kaplumba_engine::weights::WeightArena;

#[test]
fn residency_set_tracks_the_inference_queue_and_detaches_cleanly() {
    let context = match MetalContext::new() {
        Ok(c) => c,
        Err(_) => {
            println!("Metal unavailable; skipping");
            return;
        }
    };

    let mut arena = WeightArena::new(context, 4096, 4096).expect("failed to create WeightArena");
    arena
        .allocate(4096)
        .expect("failed to allocate arena buffer");
    let loader_queue = arena.context().queue().clone();
    let inference_queue = arena.context().device().new_command_queue();
    let mut registration = arena
        .create_residency_set_with(&inference_queue, &[])
        .expect("failed to create and attach weight residency set");
    assert_eq!(registration.allocation_count(), 1);
    assert!(registration.is_attached_to_queue(&inference_queue));
    assert!(!registration.is_attached_to_queue(&loader_queue));

    // Registration cannot be moved to another queue. Explicit detach is
    // idempotent; dropping a live registration exercises its automatic detach.
    registration.detach();
    registration.detach();
    assert!(!registration.is_attached_to_queue(&inference_queue));
    drop(registration);

    let loader_registration = arena
        .create_residency_set(&loader_queue)
        .expect("failed to create loader-queue control registration");
    assert!(loader_registration.is_attached_to_queue(&loader_queue));
    assert!(!loader_registration.is_attached_to_queue(&inference_queue));
    drop(loader_registration);
}
