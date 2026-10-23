//! Bounded allocation screen; no checkpoint and no production policy changes.
use kaplumba_engine::{
    gpu_cache::{EMPTY_POSITION, GpuKvCache},
    model::ForwardScratch,
};
use metal::Device;

fn pattern(row: usize, column: usize) -> u16 {
    (row as u16)
        .wrapping_mul(131)
        .wrapping_add((column as u16).wrapping_mul(7))
}

fn walk(device: &Device, ceiling: usize, expected_capacity: usize) -> usize {
    let mut cache = GpuKvCache::new(device, 512, 4, 512).unwrap();
    let mut live = 0;
    while live < 20_000 {
        let end = (live + 1024).min(20_000);
        cache.ensure_capacity(device, end, ceiling).unwrap();
        let capacity = cache.capacity();
        assert_eq!(
            cache.keys().length(),
            (capacity * 2048 * 2) as u64,
            "actual key allocation length"
        );
        assert_eq!(
            cache.values().length(),
            (capacity * 2048 * 2) as u64,
            "actual value allocation length"
        );
        assert_eq!(cache.positions().length(), (capacity * 4) as u64);
        assert_eq!(cache.reserve(live, end - live, true).unwrap(), live);
        // Read every migrated element, not only an allocation estimate.
        unsafe {
            let keys = std::slice::from_raw_parts_mut(
                cache.keys().contents().cast::<u16>(),
                capacity * 2048,
            );
            let values = std::slice::from_raw_parts_mut(
                cache.values().contents().cast::<u16>(),
                capacity * 2048,
            );
            let positions = std::slice::from_raw_parts_mut(
                cache.positions().contents().cast::<u32>(),
                capacity,
            );
            for row in 0..live {
                assert_eq!(positions[row], row as u32, "migrated position {row}");
                for col in 0..2048 {
                    let index = row * 2048 + col;
                    assert_eq!(
                        keys[index],
                        pattern(row, col),
                        "migrated key row={row} col={col}"
                    );
                    assert_eq!(
                        values[index],
                        pattern(row, col) ^ 0xa55a,
                        "migrated value row={row} col={col}"
                    );
                }
            }
            assert!(
                positions[live..].iter().all(|&p| p == EMPTY_POSITION),
                "new tail positions must be empty"
            );
            for row in live..end {
                positions[row] = row as u32;
                for col in 0..2048 {
                    keys[row * 2048 + col] = pattern(row, col);
                    values[row * 2048 + col] = pattern(row, col) ^ 0xa55a;
                }
            }
        }
        cache.advance(end - live);
        live = end;
    }
    assert_eq!(
        cache.capacity(),
        expected_capacity,
        "final physical capacity"
    );
    let measured = cache.keys().length() + cache.values().length() + cache.positions().length();
    if ceiling == 20_000 {
        let identity = cache.keys().contents();
        assert!(cache.ensure_capacity(device, 20_001, ceiling).is_err());
        assert_eq!(
            cache.keys().contents(),
            identity,
            "failed growth retains old allocation"
        );
    }
    cache.reset_to_capacity(device, 512).unwrap();
    assert_eq!(cache.capacity(), 512);
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.keys().length(), 512 * 2048 * 2);
    measured as usize
}

#[test]
#[ignore = "real Metal allocation; serialize through scripts/gpuq"]
fn actual_capacity_and_scratch_savings() {
    kaplumba_engine::gpu_lock::acquire("allocation preflight").unwrap();
    let device = Device::system_default().unwrap();
    let p32 = walk(&device, 32_768, 22_765);
    let p20 = walk(&device, 20_000, 20_000);
    assert_eq!(
        (p32 - p20) * 10,
        226_619_400,
        "ten full-layer allocation saving"
    );
    let mut scratch = ForwardScratch::new(
        1024,
        5376,
        16384,
        4096,
        21504,
        262144,
        kaplumba_kernels::attention::decode_partial_elements(32, 512),
        1024 * 32 * (512 + 2),
    )
    .unwrap();
    let before = scratch.resident_bytes();
    let removed_lengths = scratch.q.length() + scratch.attended.length();
    assert!(scratch.gate.length() >= scratch.q.length());
    assert!(scratch.up.length() >= scratch.attended.length());
    scratch.q = scratch.gate.clone();
    scratch.attended = scratch.up.clone();
    assert_eq!(
        scratch.q.contents(),
        scratch.gate.contents(),
        "Q must share gate owner"
    );
    assert_eq!(
        scratch.attended.contents(),
        scratch.up.contents(),
        "attended must share up owner"
    );
    assert_ne!(
        scratch.q.contents(),
        scratch.attended.contents(),
        "attention input/output must remain disjoint"
    );
    let after = scratch.resident_bytes();
    assert_eq!(before - after, removed_lengths);
    assert_eq!(before - after, 67_108_864);
    println!(
        "PF1 p32_one_full_bytes={p32} p20_one_full_bytes={p20} ten_full_saving={} scratch_before={before} scratch_after={after} scratch_saving={} combined_saving={}",
        (p32 - p20) * 10,
        before - after,
        (p32 - p20) as u64 * 10 + before - after
    );
}
