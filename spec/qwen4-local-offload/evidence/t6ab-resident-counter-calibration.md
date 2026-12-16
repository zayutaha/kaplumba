# T6ab.1 resident-counter calibration

Date: 2026-12-05. Hardware/software: Apple M4 Pro, arm64, macOS 27.0. Inkling was idle and its backend was stopped before running the controlled probe. No Qwen4 model was loaded for this task.

## Controlled child-process test

The test samples a child through the same external `sample_process(pid)` API the model supervisor uses. The child maps and touches 64 MiB of anonymous memory and 64 MiB of a read-only clean file mapping, then holds both mappings while the parent records `vmmap -summary` and `/usr/bin/footprint -p`.

First, the test was run against the old charged-only sampler. It failed as intended:

```text
charged before: 1,524,120 bytes
charged after: 68,715,000 bytes
charged increase: 67,190,880 bytes
required for 128 MiB touched: 100,663,296 bytes
vmmap TOTAL resident: 193.3 MiB
footprint TOTAL: 66 MB Dirty + 65 MB Clean
result: FAILED — charged footprint missed the clean mapping
```

After adding `PROC_PIDTASKINFO.pti_resident_size`, the test passed:

```text
resident before: 2,539,520 bytes
resident after: 136,773,632 bytes
resident increase: 134,234,112 bytes (127.97 MiB)
expected touched: 128 MiB
charged before: 1,507,736 bytes
charged after: 68,715,000 bytes
vmmap TOTAL resident: 194.1 MiB
footprint TOTAL: 66 MB Dirty + 65 MB Clean
result: PASSED
```

The `vmmap` absolute total is about 63.7 MiB above the process resident counter, consistent with the shared dyld/system pages that `vmmap` includes. The resident delta tracks both touched mappings; charged footprint tracks the anonymous pages and does not account for the clean mapped file pages. The test also asserts the separate Dirty and Clean totals reported by `footprint` are each at least 32 MiB.

## API and limits

The workspace's pinned libc (`0.2.189`) and the installed macOS SDK expose `PROC_PIDTASKINFO`, `proc_pidinfo`, and `proc_taskinfo.pti_resident_size`; the field is measured in bytes. The result must be exactly `size_of::<proc_taskinfo>()`; short and failed reads are errors. The sampler reads process identity before and after the resident query and rejects a PID reuse/change. It rejects zero resident bytes and never substitutes zero on error.

`proc_pidinfo` is a libproc interface and is not treated as a guaranteed stable API contract. The build fails closed if this OS interface changes; keep calibration tied to the OS version and retain the controlled test. A self-process Mach task query would not work for `guarded-command`, which must sample its child.

Sources inspected: macOS SDK `sys/proc_info.h`; pinned libc `src/unix/bsd/apple/mod.rs`; XNU's `proc_info.h` defines the `PROC_PIDTASKINFO` result size, and its task-info header describes resident size in bytes: [XNU proc_info.h](https://github.com/apple/darwin-xnu/blob/main/bsd/sys/proc_info.h), [XNU task-info header](https://github.com/apple/darwin-xnu/blob/main/bsd/sys/bsdtask_info.h).

## Test command

```bash
cargo +stable test -p kaplumba-memory-guard --test resident_accounting -- --nocapture
```

The first run before the sampler change failed with the expected 67.2 MB versus 100.7 MB diagnostic. The corrected run passed in 0.57 s. This validates the counter for the tested child process and current macOS build; it does not yet switch the production cap from charged to resident bytes. That is T6ab.2.
