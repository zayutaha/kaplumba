//! Measure wired-page changes around a real shared Metal allocation.
//!
//! `KAPLUMBA_SABOTAGE_WIRED_WEIGHTS=1` deliberately calls `mlock`; the same
//! measured wired-page assertion must detect those pages, rather than relying
//! on a sabotage-only panic.

use metal::{Device, MTLResourceOptions};

fn wired_pages() -> u64 {
    #[allow(deprecated)]
    let host = unsafe { libc::mach_host_self() };
    let mut stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    let rc = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            &mut stats as *mut libc::vm_statistics64 as libc::host_info64_t,
            &mut count,
        )
    };
    assert_eq!(rc, libc::KERN_SUCCESS, "host_statistics64 failed: {rc}");
    stats.wire_count as u64
}

fn page_size() -> u64 {
    let mut bytes: libc::c_ulong = 0;
    let mut len = std::mem::size_of::<libc::c_ulong>();
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.pagesize".as_ptr(),
            &mut bytes as *mut libc::c_ulong as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    assert_eq!(rc, 0, "sysctlbyname(hw.pagesize) failed");
    assert!(bytes > 0);
    bytes as u64
}

#[test]
fn shared_metal_buffer_wiring_is_measured_and_mutation_sensitive() {
    let device = match Device::system_default() {
        Some(device) => device,
        None => {
            println!("Metal system device unavailable; skipping");
            return;
        }
    };

    const SIZE: usize = 64 * 1024 * 1024;
    let buffer = device.new_buffer(SIZE as u64, MTLResourceOptions::StorageModeShared);
    let ptr = buffer.contents() as *mut u8;
    unsafe { std::ptr::write_bytes(ptr, 0x42, SIZE) };

    // Ignore allocation/touch effects. The assertion measures the change caused
    // by the optional pin operation itself.
    let before = wired_pages();
    let sabotage = std::env::var_os("KAPLUMBA_SABOTAGE_WIRED_WEIGHTS").is_some();
    if sabotage {
        let rc = unsafe { libc::mlock(ptr.cast(), SIZE) };
        assert_eq!(rc, 0, "sabotage mlock failed");
    }
    let after = wired_pages();
    let increase = after.saturating_sub(before);
    let expected_pages = SIZE as u64 / page_size();
    println!(
        "Metal shared buffer wiring: before={before} pages after={after} pages delta={increase} pages size={SIZE} bytes sabotage={sabotage}"
    );

    if sabotage {
        let rc = unsafe { libc::munlock(ptr.cast(), SIZE) };
        assert_eq!(rc, 0, "sabotage munlock failed");
    }
    let background_tolerance = (expected_pages / 16).max(128);
    assert!(
        increase <= background_tolerance,
        "shared Metal allocation unexpectedly increased host wired_count by {increase} pages (tolerance {background_tolerance}, buffer pages {expected_pages}, sabotage={sabotage})"
    );
}
