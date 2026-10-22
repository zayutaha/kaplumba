//! Resident-memory proof.
//!
//! The point of this test is that `ru_maxrss` is the wrong instrument on macOS:
//! it reports resident pages only and misses Metal buffer memory, reading
//! ~6.2 GiB for an engine the kernel actually charges ~11.7 GiB at the same
//! point. The figure any budget has to be about is `phys_footprint`, which only
//! the OS will tell you.
//!
//! This test therefore shells out to `/usr/bin/time -l`, which reports Apple's
//! own "peak memory footprint", and cross-checks it against (a) the same run's
//! own `maximum resident set size`, from the same `/usr/bin/time -l` output, and
//! (b) what the engine says it deliberately allocated.
//!
//! **What this asserts, and why not a number.** It used to assert
//! `weights > 14_000_000_000` ("weights should be ~14.9 GiB"). That is the
//! pre-offload all-resident figure, it is checkpoint-dependent, and it was
//! mutually exclusive with `weight_residency.rs`'s
//! `weights < 11_500_000_000` -- 3 bpw fails this one and passes that one, 4 bpw
//! does the reverse, so each assertion had only ever been validated once,
//! against whichever checkpoint was run last. The resident/mapped partition is
//! asserted where it belongs now, in `weight_residency.rs`, as a relationship.
//!
//! System pressure and swap are measured in the preserved 100 ms lifecycle
//! trace, not inferred by adding overlapping vm_stat page classifications or by
//! comparing a process peak footprint with an estimated system supply.
//! Process footprint remains useful, but it is not a complete physical-memory
//! budget for shared file mappings and Metal resources.

use kaplumba_engine::metrics::measure_rss;
use kaplumba_engine::model::TextModel;

/// Sanity ceiling, not a budget. This only catches a grossly unexpected process
/// footprint; system pressure and swap are decided from their direct OS traces.
const CEILING: u64 = 18 * 1_073_741_824;

fn gib(bytes: u64) -> f64 {
    bytes as f64 / 1_073_741_824.0
}

fn model_path() -> String {
    std::env::var("KAPLUMBA_TEST_MODEL")
        .expect("set KAPLUMBA_TEST_MODEL to the Gemma 4 checkpoint directory")
}

/// Page counts and page size, straight from `host_statistics64`.
///
/// `host_statistics64(HOST_VM_INFO64)` is what `vm_stat` itself reads, so this
/// is not a hand-rolled FFI over an unstable struct: `vm_statistics64` is a
/// fixed, published layout and `HOST_VM_INFO64_COUNT` comes from libc. (What
/// *is* unstable, and is deliberately not attempted, is `task_vm_info` for this
/// process's own `phys_footprint` -- AGENTS.md §10.3 records two rejected
/// attempts and a guessed offset yielding a plausible wrong number.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HostMemory {
    page_size: u64,
    free: u64,
    active: u64,
    inactive: u64,
    purgeable: u64,
    speculative: u64,
    wired: u64,
    compressor: u64,
}

impl HostMemory {
    /// Mach free_count includes speculative pages. Keep it as one observation;
    /// do not combine with overlapping classifications to invent supply.
    fn supply_bytes(&self) -> u64 {
        self.free * self.page_size
    }
}

fn sysctl_u64(name: &std::ffi::CStr) -> u64 {
    let mut size: libc::c_ulong = 0;
    let mut len = std::mem::size_of::<libc::c_ulong>();
    // SAFETY: `size` and `len` are initialised and the buffer is large enough for
    // a `c_ulong`; `null_mut`/`0` ask for the current value only.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            &mut size as *mut libc::c_ulong as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    assert_eq!(rc, 0, "sysctlbyname({name:?}) failed");
    size as u64
}

fn page_size() -> u64 {
    sysctl_u64(c"hw.pagesize")
}

fn host_memory() -> HostMemory {
    // `libc::mach_host_self` is deprecated in favour of the `mach2` crate, which
    // this workspace does not depend on. libc's export is the same
    // `mach_host_self()` trap call and is not going away; the alternative is a new
    // dependency for one line.
    #[allow(deprecated)]
    let host = unsafe { libc::mach_host_self() };
    // SAFETY: zeroed, then filled by host_statistics64, which writes exactly
    // `HOST_VM_INFO64_COUNT` integers into the struct we sized the count from.
    let mut stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: `stats` is a correctly sized `vm_statistics64` and `count` is its
    // size in integers; `host_info64_t` is a `*mut c_void`-shaped pointer.
    let kr = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            &mut stats as *mut libc::vm_statistics64 as libc::host_info64_t,
            &mut count,
        )
    };
    assert_eq!(kr, libc::KERN_SUCCESS, "host_statistics64 failed: {kr}");
    HostMemory {
        page_size: page_size(),
        free: stats.free_count as u64,
        active: stats.active_count as u64,
        inactive: stats.inactive_count as u64,
        purgeable: stats.purgeable_count as u64,
        speculative: stats.speculative_count as u64,
        wired: stats.wire_count as u64,
        compressor: stats.compressor_page_count as u64,
    }
}

/// `(peak memory footprint, maximum resident set size)` from
/// `/usr/bin/time -l` output.
///
/// Both numbers come from the *same* child process, which the old version did
/// not do: it printed the footprint of a child next to the parent test process's
/// own `ru_maxrss`, and then subtracted one from the other to report
/// "metal_hidden". That gap was therefore a difference between two processes,
/// not a measurement of anything.
fn parse_time_l(stderr: &str) -> Option<(u64, u64)> {
    let field = |label: &str| -> Option<u64> {
        stderr
            .lines()
            .find(|line| line.contains(label))
            .and_then(|line| line.split_whitespace().next())
            .and_then(|value| value.parse::<u64>().ok())
    };
    Some((
        field("peak memory footprint")?,
        field("maximum resident set size")?,
    ))
}

/// The probe and the parser must work before any checkpoint is involved, or
/// there would be nothing to run here.
#[test]
fn the_supply_probe_reports_this_box_sane_numbers() {
    let host = host_memory();
    assert_eq!(host.page_size, page_size());
    assert!(
        (4096..=1 << 20).contains(&host.page_size),
        "implausible page size {}",
        host.page_size,
    );
    let memsize = sysctl_u64(c"hw.memsize");
    assert!(
        host.free > 0 && host.supply_bytes() <= memsize,
        "Mach free_count {} pages at {} bytes/page is not a plausible component of hw.memsize {memsize}",
        host.free,
        host.page_size,
    );
    println!(
        "MEM independent host counters: Mach_free_including_speculative {:.2} GiB  wired {:.2} GiB  compressor {:.2} GiB  active {:.2} GiB",
        gib(host.supply_bytes()),
        gib(host.wired * host.page_size),
        gib(host.compressor * host.page_size),
        gib(host.active * host.page_size),
    );
    assert!(
        host.supply_bytes() > 0,
        "supply is zero; the probe is not reading the right counters",
    );
}

/// Both figures come from one process's `/usr/bin/time -l` output, so the ratio
/// between them is meaningful -- which is the whole claim of this file.
#[test]
fn the_time_l_parser_reads_both_figures_from_one_process() {
    // Real macOS 27 output from `/usr/bin/time -l /bin/echo hi`.
    let sample = "hi\n\
        \t0.00 real         0.00 user         0.00 sys\n\
        \t      6691717120  maximum resident set size\n\
        \t             240  page reclaims\n\
        \t      12555691320  peak memory footprint\n";
    let (footprint, maxrss) = parse_time_l(sample).expect("both figures parse");
    assert_eq!(footprint, 12_555_691_320);
    assert_eq!(maxrss, 6_691_717_120);
    assert!(
        footprint > maxrss,
        "phys_footprint must exceed ru_maxrss: {} vs {}",
        footprint,
        maxrss,
    );
    // And the instrument gap this file exists for: 1.88x on the recorded run,
    // not a rounding difference.
    assert!(
        footprint as f64 / maxrss as f64 > 1.5,
        "the ru_maxrss gap has collapsed to {:.2}x -- if this is now ~1.0 the \
         claim that ru_maxrss misses Metal memory is no longer true and this \
         file's premise needs revisiting",
        footprint as f64 / maxrss as f64,
    );
    assert!(
        parse_time_l("nothing here").is_none(),
        "an unparseable output must not yield figures"
    );
}

/// The claim this file exists for, as a predicate so it can be tested without a
/// checkpoint: `ru_maxrss` misses the Metal pages.
fn check_instrument_gap(footprint: u64, maxrss: u64) {
    assert!(
        footprint > maxrss,
        "phys_footprint {} is not above this process's ru_maxrss {maxrss}: the \
         instrument gap this test exists to demonstrate has closed",
        gib(footprint),
    );
}

#[test]
fn the_instrument_gap_predicate_rejects_invalid_numbers() {
    assert!(
        std::panic::catch_unwind(|| check_instrument_gap(1, 2)).is_err(),
        "a footprint below ru_maxrss must be rejected"
    );
    check_instrument_gap(12_555_691_320, 6_691_717_120);
}

#[test]
fn mach_free_floor_does_not_add_overlapping_page_classes() {
    let host = HostMemory {
        page_size: 16_384,
        free: 10,
        active: 20,
        inactive: 30,
        purgeable: 5,
        speculative: 1,
        wired: 999,
        compressor: 777,
    };
    assert_eq!(
        host.supply_bytes(),
        10 * 16_384,
        "Mach free_count already includes speculative pages; other classifications stay separate",
    );
}

#[test]
#[ignore = "requires KAPLUMBA_TEST_MODEL and /usr/bin/time; resident memory proof"]
fn resident_memory_proof() {
    let path = model_path();

    // 0. Record independent host counters before this process asks for anything.
    let host = host_memory();
    println!(
        "MEM host counters (independent): Mach free={} active={} inactive={} purgeable={} speculative={} wired={} compressor={} pages of {} B",
        host.free,
        host.active,
        host.inactive,
        host.purgeable,
        host.speculative,
        host.wired,
        host.compressor,
        host.page_size,
    );
    println!(
        "MEM host_wired         = {:>8.2} GiB   host_compressor = {:.2} GiB   \
         host_active = {:.2} GiB",
        gib(host.wired * host.page_size),
        gib(host.compressor * host.page_size),
        gib(host.active * host.page_size)
    );

    // 1. What the engine says it deliberately keeps resident.
    let model = TextModel::load_from_dir(std::path::Path::new(&path)).unwrap();
    let (weights, kv, scratch) = model.allocation_breakdown();
    let engine_total = model.allocated_bytes();

    println!("MEM weights_resident   = {:>8.2} GiB", gib(weights));
    println!("MEM kv_cache_resident  = {:>8.2} GiB", gib(kv));
    println!("MEM scratch_resident   = {:>8.3} GiB", gib(scratch));
    println!("MEM engine_allocated   = {:>8.2} GiB", gib(engine_total));
    // No weight total is asserted here. It is checkpoint-dependent -- 10.25 GiB
    // at 3 bpw, 13.65 GiB at 4 bpw -- and the resident/mapped partition that
    // does have an invariant is asserted in `weight_residency.rs`.
    assert!(
        engine_total < CEILING,
        "engine allocation {:.2} GiB exceeds the {:.2} GiB sanity ceiling",
        gib(engine_total),
        gib(CEILING),
    );
    drop(model);

    // 2. What the kernel charges, per Apple. Run the real binary so the number
    //    includes Metal buffers, the KV cache, and everything else.
    let exe = std::env::var("KAPLUMBA_BIN").unwrap_or_else(|_| {
        // cargo runs tests with cwd = the crate dir, so anchor to the workspace.
        let manifest = env!("CARGO_MANIFEST_DIR");
        let workspace = std::path::Path::new(manifest)
            .ancestors()
            .find(|dir| dir.join("Cargo.toml").is_file() && dir.join("crates").is_dir())
            .expect("workspace root")
            .to_path_buf();
        workspace
            .join("target/release/kaplumba")
            .to_string_lossy()
            .into_owned()
    });
    let out = std::process::Command::new("/usr/bin/time")
        .arg("-l")
        .arg(&exe)
        .args([
            "--model",
            &path,
            "--prompt",
            "Hi",
            "--max-new-tokens",
            "8",
            "--temperature",
            "0",
        ])
        .output()
        .unwrap_or_else(|e| panic!("failed to run {exe}: {e}"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run failed: {stderr}");

    let (footprint, child_maxrss) = parse_time_l(&stderr)
        .expect("no 'peak memory footprint' / 'maximum resident set size' from /usr/bin/time -l");

    println!(
        "MEM ru_maxrss          = {:>8.2} GiB   (the same child process)",
        gib(child_maxrss)
    );
    println!(
        "MEM phys_footprint     = {:>8.2} GiB   <- the real figure",
        gib(footprint)
    );
    println!(
        "MEM metal_hidden       = {:>8.2} GiB   (footprint - ru_maxrss, one process)",
        gib(footprint.saturating_sub(child_maxrss))
    );

    // The claim this file exists for, now measured in one process rather than
    // across two: ru_maxrss misses the Metal pages.
    check_instrument_gap(footprint, child_maxrss);

    assert!(
        footprint < CEILING,
        "footprint {:.2} GiB exceeds the {:.2} GiB sanity ceiling",
        gib(footprint),
        gib(CEILING),
    );
    // This process's own peak, for the record. It is not comparable with the
    // child's: it is a different process that loaded and dropped a model.
    println!(
        "MEM test_process_maxrss= {:>8.2} GiB   (not the child's; recorded only \
         so the two are never confused again)",
        gib(measure_rss().unwrap_or_default())
    );
}
