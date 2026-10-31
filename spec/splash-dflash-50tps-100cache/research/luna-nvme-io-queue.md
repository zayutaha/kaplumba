# NVMe direct I/O and Darwin SSD queue research

Date: 2026-10-31  
Target: Apple Silicon M4 Pro, macOS 15/26, internal Apple NVMe  
Workload: one binary expert of 1,493,120 bytes (about 1.424 MiB), split at
`kAheadPieceBytes = 512 << 10`  
Goal: reduce dispatch-to-data-ready latency, not maximize bulk-file bandwidth

## Conclusion

Splash is already using the correct public macOS mechanism for uncached file
reads: an `O_RDONLY | O_CLOEXEC` descriptor with `fcntl(fd, F_NOCACHE, 1)` and
absolute-position `pread`. macOS does not expose Linux's regular-file
`O_DIRECT` contract in the public SDK. `F_NODIRECT` exists, but its documented
and XNU-described purpose is to relax/direct *writes* in conjunction with
`F_NOCACHE`; it is not a read-side replacement for `F_NOCACHE`.

The first implementation experiment should therefore be:

1. Keep `F_NOCACHE`.
2. Use a separate runtime-expert descriptor with `F_RDAHEAD = 0`, so APFS does
   not add file-system read-ahead to Splash's already explicit expert
   read-ahead. Do not change the descriptor used for a sequential loader until
   its startup path has been measured.
3. Derive the alignment from `getpagesize()`/`sysconf(_SC_PAGESIZE)` rather
   than hard-coding 16 KiB. On the target machine it is 16 KiB, but Apple says
   page size is an architecture-dependent value and should be queried.
4. Preserve page-aligned file offset, destination pointer, and widened I/O
   length for stored/repacked rows. Verify the `MTLBuffer.contents()` base is
   page-aligned once when the staging buffer is created; if that is not true,
   use explicitly page-aligned shared memory and
   `MetalBackend::wrapSharedMemory()`.
5. Keep the existing persistent `pread` worker pool as the default. Benchmark
   Darwin POSIX AIO as a separate backend, but do not assume it is a native
   NVMe submission-queue bypass: XNU services AIO through its own work queue,
   so it may merely replace Splash's already-warm worker threads with another
   layer of scheduling.

The current 512 KiB piece size and 16 read-ahead workers are plausible starting
points, but there is no public API that reports the internal Apple NVMe queue
depth. Tune piece size and in-flight count by interleaved latency measurements
on the M4 Pro, not by increasing `kSsdReaders` blindly. A single 1,493,120-byte
expert needs only three 512 KiB-sized pieces if it is one contiguous range; the
last native piece is 444,544 bytes. If the source range starts on a page, its
page-widened last I/O is 458,752 bytes, adding only 14,208 bytes. The actual
number of requests can be higher because Splash stores the three projections
separately.

No M4 latency result is claimed in this note. The recommendations below are a
source/API analysis and an A/B plan.

## Current Splash path

The inspected source is `/private/tmp/splash-t10a-slot-trace`.

- `runtime/model/WeightSource.cpp:23-35` implements `readWeightBytes()` as a
  retrying synchronous `pread` loop. It handles `EINTR`, short reads, and
  truncation correctly for a normal file.
- `runtime/model/WeightSource.cpp:42-58` opens each source with
  `O_RDONLY | O_CLOEXEC`, then sets `F_NOCACHE` on that descriptor.
- `runtime/model/ExpertStore.cpp:219-226` defines a hard-coded 16 KiB page
  and a 512 KiB ahead piece. `runtime/model/ExpertStore.cpp:970-988` widens
  stored file runs to page boundaries, starts each run at a page-aligned
  staging place, and divides it into pieces.
- `runtime/model/ExpertStore.cpp:993-1034` calls `WeightSource::readFile()`
  directly into the shared Metal staging buffer.
- `runtime/model/ExpertStore.cpp:1118-1145` dispatches demand pieces through
  `SsdReaders::run()`; a read-ahead piece that has already completed is reused
  without another read.
- `runtime/model/ExpertStore.cpp:1568-1580` dispatches read-ahead pieces to at
  most `kAheadReaders` (16) persistent workers.
- `runtime/model/SsdReaders.cpp:81-103` creates the workers once, and
  `runtime/model/SsdReaders.cpp:265-280` gives them `QOS_CLASS_USER_INITIATED`.
  `runNow()` wakes the other workers while the calling thread performs one
  task, so a demand batch of at most 32 pieces does not wait for a fresh thread
  to be created.
- `runtime/metal/MetalBackend.mm:1856-1891` explicitly validates page
  alignment for `wrapSharedMemory()`. In contrast,
  `allocateBuffer()` does not expose an alignment guarantee in the inspected
  C++ interface; validate the returned contents pointer before relying on it
  for uncached I/O.

This means that increasing the global `kSsdReaders = 32` cannot improve one
three-piece expert read by itself. The demand batch already runs its pieces in
parallel. It can only help if the expert's three projections produce more than
the available worker slots, or if several expert reads are concurrently
demanded.

## Darwin API findings

### `F_NOCACHE` is the public read-side choice

Apple's `fcntl(2)` documentation defines `F_NOCACHE` as turning data caching
off/on. Apple's file-system performance guidance recommends aligned buffers
for uncached reads and recommends grouping transfers, but does not document a
public `O_DIRECT` flag for regular files.

The XNU public header has:

```c
#define F_RDAHEAD  45  /* turn read ahead off/on for this fd */
#define F_NOCACHE  48  /* turn data caching off/on for this fd */
#define F_NODIRECT 62  /* write-side direct-write behavior with F_NOCACHE */
```

The relevant distinction is visible in XNU:

- `bsd/kern/kern_descrip.c` sets the per-file flags `FNOCACHE` and
  `FNORDAHEAD` for `F_NOCACHE` and `F_RDAHEAD`.
- `bsd/vfs/vfs_vnops.c:1044-1121` turns `FNOCACHE` into the per-I/O
  `IO_NOCACHE` flag and `FNORDAHEAD` into `IO_RAOFF` for reads.
- The same file's write path handles `F_NODIRECT` as `IO_NODIRECT`; its nearby
  comments explicitly discuss direct synchronous **writes** and relaxed
  alignment/size restrictions for nocache writes.
- XNU's public `bsd/sys/fcntl.h` has no `O_DIRECT` definition.

Therefore:

- Do not add `O_DIRECT` to `open()` on macOS. It is not a portable/public
  Darwin regular-file interface and may be rejected or accidentally collide
  with a platform-specific flag.
- Do not use `F_NODIRECT` to tune reads.
- Do not use `F_GLOBAL_NOCACHE` for this workload. It changes caching at the
  vnode/file level and is broader than the per-descriptor policy Splash needs.
- Keep `F_NOCACHE` per descriptor. It prevents the one-shot expert stream from
  polluting the buffer cache, which is especially important when the model is
  much larger than memory.

References:

- [Apple `fcntl(2)` manual page](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/fcntl.2.html)
- [Apple file-system performance guidance](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/FileSystem/Articles/FilePerformance.html)
- [XNU `bsd/sys/fcntl.h`](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/fcntl.h)
- [XNU `bsd/kern/kern_descrip.c`](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_descrip.c)
- [XNU `bsd/vfs/vfs_vnops.c`](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/vfs/vfs_vnops.c)

### Disable file-system read-ahead on the runtime expert descriptor

Splash already predicts experts and performs explicit read-ahead. `F_RDAHEAD`
is per descriptor, and XNU maps `fcntl(fd, F_RDAHEAD, 0)` to `IO_RAOFF` on
subsequent reads. That is the appropriate Darwin knob to test for random expert
loads.

The safest layout is two descriptors for a source file:

- the existing descriptor for model parsing/sequential loading;
- a runtime descriptor with `F_NOCACHE` and `F_RDAHEAD = 0` for expert reads.

If a source is never read sequentially after startup, using one descriptor is
acceptable and should be the first low-risk experiment. If `F_RDAHEAD = 0`
hurts a sequential restore, keep the descriptors separate rather than toggling
the flag around individual reads.

Suggested Darwin-specific helper for `WeightSource.cpp`:

```cpp
#if defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

int openRuntimeExpertFile(const std::filesystem::path &path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    throw std::system_error(errno, std::generic_category(),
                            "open runtime expert source " + path.string());
  }

  auto closeOnFailure = [&] {
    const int error = errno;
    ::close(fd);
    errno = error;
  };

#if defined(__APPLE__)
  // Per-descriptor: this stream must not populate the file cache.
  if (::fcntl(fd, F_NOCACHE, 1) < 0) {
    closeOnFailure();
    throw std::system_error(errno, std::generic_category(),
                            "fcntl(F_NOCACHE) " + path.string());
  }
  // Splash performs its own expert read-ahead and priority ordering.
  if (::fcntl(fd, F_RDAHEAD, 0) < 0) {
    closeOnFailure();
    throw std::system_error(errno, std::generic_category(),
                            "fcntl(F_RDAHEAD) " + path.string());
  }
#endif
  return fd;
}
```

In production, make `closeOnFailure()` preserve the original error before
constructing the exception (as above), store this descriptor in
`WeightSource::Impl`, and route only `ExpertStore::readPiece()`'s stored-file
case through it. Metadata/parser reads should continue using the original
descriptor. If the additional descriptor is not worth the lifecycle/API
surface, apply only `F_RDAHEAD = 0` to the existing descriptor and measure the
startup restore path before keeping it.

### Alignment: query the page size and preserve the widened-range invariant

Apple's arm64 porting guidance says not to assume a page size and recommends
fetching it dynamically. The target reports 16,384 bytes (`getconf PAGESIZE`
on the M4 Pro in this environment), but the source should not encode that as a
Darwin ABI fact.

Use one process-wide helper, not a system call in every `pread`:

```cpp
#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <unistd.h>

namespace splash::model {

inline std::size_t darwinIoPageBytes() {
  static const std::size_t page = [] {
    const long value = ::sysconf(_SC_PAGESIZE);
    if (value <= 0 || (static_cast<unsigned long>(value) &
                       (static_cast<unsigned long>(value) - 1)) != 0) {
      throw std::runtime_error("invalid system page size");
    }
    return static_cast<std::size_t>(value);
  }();
  return page;
}

inline std::uint64_t alignDownToPage(std::uint64_t value) {
  const std::uint64_t page = darwinIoPageBytes();
  return value / page * page;
}

inline std::uint64_t alignUpToPage(std::uint64_t value) {
  const std::uint64_t page = darwinIoPageBytes();
  if (value > std::numeric_limits<std::uint64_t>::max() - (page - 1))
    throw std::overflow_error("page alignment overflow");
  return (value + page - 1) / page * page;
}

} // namespace splash::model
```

Then replace `kPageBytes` in `ExpertStore.cpp` with the helper's value. Keep
the existing `Run` shape: `run.offset` is page-aligned, `run.at` is a
page-aligned staging place, and `run.bytes` includes the widened head/tail.
That lets each direct read use the exact destination for its widened range
without a bounce buffer or copy.

At staging allocation time, add a one-time check, not a hot-loop check:

```cpp
const std::size_t page = darwinIoPageBytes();
void *base = impl.staging.contents();
if (!base || reinterpret_cast<std::uintptr_t>(base) % page != 0 ||
    impl.staging.sizeBytes() % page != 0) {
  throw std::runtime_error("expert staging is not page aligned for uncached I/O");
}
```

The `Places` layout already adds one page of slack after each native expert
width. Retain that slack: it is what makes a widened tail safe when an expert
is not itself page-sized. Do not simply change `readPiece()` to read a widened
range into a buffer with no checked tail capacity.

If the check ever fails for `allocateBuffer()`, an explicit shared-memory
fallback is available in the inspected backend. It should be used only after
the check demonstrates a real need, because it changes Metal allocation and
memory-accounting behavior:

```cpp
#include <cstdlib>
#include <memory>
#include <new>

struct PageAlignedMemory {
  void *address = nullptr;
  std::size_t bytes = 0;
  std::shared_ptr<void> owner;
};

PageAlignedMemory makePageAlignedMemory(std::size_t bytes) {
  const std::size_t page = darwinIoPageBytes();
  const std::size_t rounded =
      (bytes + page - 1) / page * page;
  void *address = nullptr;
  if (::posix_memalign(&address, page, rounded) != 0)
    throw std::bad_alloc();
  std::shared_ptr<void> owner(address, [](void *p) { std::free(p); });
  return {address, rounded, std::move(owner)};
}

// Example at the ExpertStore staging allocation site:
PageAlignedMemory memory = makePageAlignedMemory(places.bytes());
impl.staging = backend.wrapSharedMemory(
    memory.address, memory.bytes, std::move(memory.owner), "experts/staging");
```

The real implementation must retain `memory.owner` for as long as the
`MetalBuffer` can be used. `wrapSharedMemory()` itself retains the owner in the
inspected backend, but the local variable above is intentionally shown as an
object whose ownership is moved into that call. Do not use `aligned_alloc`
without rounding the size to its alignment requirement.

References:

- [Apple: addressing architecture differences in macOS code](https://developer.apple.com/documentation/Apple-Silicon/addressing-architectural-differences-in-your-macos-code)
- [XNU arm64 VM parameters](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/arm/vm_param.h)

### Do not use a bounce buffer for the normal stored-row path

For this workload, a bounce buffer would add a CPU copy after the SSD transfer
and delay the actual “data ready in memory” point. The existing destination is
already the final shared staging allocation used by Metal. Use page widening
and a checked tail instead. A bounce buffer is appropriate only as a fallback
for a genuinely unaligned source/destination that cannot be represented by the
`Places` slack.

## Queue and dispatch strategy

### Keep the persistent `pread` pool as the baseline

The current pool has useful properties for this latency target:

- threads are created once, so each read does not pay thread creation;
- `pread` does not mutate a shared file offset;
- the calling thread participates in a demand batch;
- `now_` work preempts background read-ahead through `running_`;
- `SsdReaders::Batch` retries a transient failed task once.

These semantics are more important than a nominally larger queue. In
particular, background read-ahead must not be allowed to consume the slots
needed by an expert demanded now. Keep the `now_` priority rule and measure
tail latency before changing `kAheadReaders` or `kSsdReaders`.

The target metric should be captured around the batch, not only around the
system call:

```cpp
#include <mach/mach_time.h>

const uint64_t dispatched = mach_absolute_time();
const auto batch = readers->runBatch(
    now.pieces.size(),
    [&](size_t task) { readPiece(now.groups[now.pieces[task].group],
                                 now.pieces[task], false); },
    true);
const uint64_t dataReady = mach_absolute_time();
// Convert both with mach_timebase_info() outside this hot path.
```

`read_start`/`read_finish` slot tracing is useful for diagnosis, but its mutex,
`ostringstream`, and file write are not a valid latency benchmark. Use a
per-batch pair of raw timestamps/counters for the A/B result and keep tracing
disabled during the timing run.

### POSIX AIO is a worthwhile experiment, not a guaranteed optimization

Darwin provides `aio_read()` and `aio_suspend()` on the target family. The
Apple manual says the AIO control block and destination must remain unchanged
until completion. XNU's AIO implementation queues work and executes reads via
an AIO work queue before calling the ordinary file-read path. That preserves
the descriptor's `F_NOCACHE` behavior, but it also means AIO is not direct
access to the NVMe submission queue.

The current macOS 27 SDK additionally has `aio_readv()`, but its manual page
records it as a macOS 27 addition. Do not use `aio_readv()` for a macOS 15/26
deployment. `preadv()` is available much earlier, but it takes one file offset
and only scatters one contiguous file range; it cannot combine Splash's three
projections when they live at different file offsets.

A safe demand-only prototype can be shaped like this. It submits all known
stored-file pieces, waits for every completion, and keeps the AIO control
blocks alive. The production version must preserve the “drain all submitted
requests before throwing” rule shown here; otherwise an exception could free a
staging buffer while the kernel is still writing it.

```cpp
#if defined(__APPLE__)
#include <aio.h>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <span>
#include <system_error>
#include <vector>

struct DirectReadRequest {
  int fd = -1;
  off_t offset = 0;
  void *destination = nullptr;
  std::size_t bytes = 0;
};

void readAioBatch(std::span<const DirectReadRequest> requests) {
  if (requests.empty()) return;

  std::vector<aiocb> controls(requests.size());
  std::vector<const aiocb *> pending;
  pending.reserve(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    aiocb &cb = controls[i];
    std::memset(&cb, 0, sizeof(cb));
    cb.aio_fildes = requests[i].fd;
    cb.aio_offset = requests[i].offset;
    cb.aio_buf = requests[i].destination;
    cb.aio_nbytes = requests[i].bytes;
    if (::aio_read(&cb) < 0) {
      // Drain already-submitted requests before reporting this error.
      const int error = errno;
      while (!pending.empty()) {
        (void)::aio_suspend(pending.data(), static_cast<int>(pending.size()), nullptr);
        for (std::size_t p = 0; p < pending.size();) {
          const aiocb *done = pending[p];
          if (::aio_error(done) == EINPROGRESS) {
            ++p;
            continue;
          }
          (void)::aio_return(const_cast<aiocb *>(done));
          pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(p));
        }
      }
      throw std::system_error(error, std::generic_category(), "aio_read");
    }
    pending.push_back(&cb);
  }

  int firstError = 0;
  while (!pending.empty()) {
    if (::aio_suspend(pending.data(), static_cast<int>(pending.size()), nullptr) < 0 &&
        errno != EINTR) {
      if (!firstError) firstError = errno;
      // Keep waiting: all submitted buffers must be quiescent before return.
      continue;
    }
    for (std::size_t p = 0; p < pending.size();) {
      aiocb *done = const_cast<aiocb *>(pending[p]);
      const int error = ::aio_error(done);
      if (error == EINPROGRESS) {
        ++p;
        continue;
      }
      const ssize_t count = ::aio_return(done); // exactly once per aiocb
      if (error && !firstError) firstError = error;
      if (!error && count != static_cast<ssize_t>(done->aio_nbytes) && !firstError)
        firstError = EIO;
      pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(p));
    }
  }
  if (firstError)
    throw std::system_error(firstError, std::generic_category(), "aio read batch");
}
#endif
```

Integration recommendation:

- add a separate `SsdReaders::runDirectReads()` or a Darwin-only helper that
  accepts explicit `{fd, offset, destination, bytes}` requests;
- use it only when all requests are stored-file pieces;
- leave generated/repacked rows on the existing `Task` API;
- initially use it for demand (`runBatch`), not read-ahead, so cancellation and
  `Batch::taken()` semantics do not need to be redesigned at the same time;
- fall back to the current `pread` path on `aio_read()` `EAGAIN`, unsupported
  filesystems, or any alignment/short-read case;
- accept AIO only if it reduces end-to-end p50 and p95 after including
  submission, completion, and Splash bookkeeping. A lower “kernel service” time
  with higher dispatch-to-ready time is a regression.

Apple's `dispatch_io_read()` is not the preferred first experiment here. It is
a high-level asynchronous channel API whose handler may be called multiple
times with `dispatch_data_t`; it adds a dispatch/callback layer and does not
give Splash the same simple in-place piece-completion semantics. It is useful
for a general asynchronous file reader, not obviously for this hot path.

References:

- [Apple `aio_read(2)` manual page](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/aio_read.2.html)
- [Apple `dispatch_io_read`](https://developer.apple.com/documentation/dispatch/dispatch_io_read)
- [XNU AIO implementation](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_aio.c)

### QoS and background reads

All current reader threads use `QOS_CLASS_USER_INITIATED`. That is sensible for
a demand batch, but speculative reads can be lower priority if they compete
with host-step work or GPU submission. Do not change QoS dynamically in the
first I/O experiment: a QoS transition can cost more than it saves for a
512 KiB request. If profiling shows speculative reads stealing CPU or storage
service from demand reads, use one of these measured designs:

1. separate persistent demand and speculative pools, with the existing
   `running_` gate still preventing speculative work while demand is active; or
2. add an explicit batch priority and set the worker thread QoS only while
   processing a batch, measuring the transition overhead.

The first design is easier to reason about but adds threads and bookkeeping.
The second preserves the pool but needs careful handling when a worker wakes
from a background batch to run `now_` work. Neither should be enabled merely
because more threads appear to mean a deeper NVMe queue.

## Benchmark plan for the M4 Pro

Measure dispatch-to-data-ready wall time with the actual expert staging
buffer, not a synthetic `malloc` destination alone. Interleave A/B trials
(`A B A B ...`) in one process and report median, p95, minimum, and spread.
Run enough repetitions to cover SSD thermal/controller variation.

### Required A/B matrix

1. **Cache policy:** current `F_NOCACHE` descriptor versus ordinary cached
   descriptor only as a diagnostic. The production candidate must retain
   `F_NOCACHE` if it avoids model-cache pollution.
2. **Read-ahead:** `F_RDAHEAD` on versus off, preferably on a separate runtime
   descriptor.
3. **Alignment:** current page-widened reads versus a deliberately unaligned
   diagnostic, then page-widened reads with runtime page size. The unaligned
   case is a control, not a candidate.
4. **Piece size:** 256 KiB, 512 KiB, 1 MiB, and one whole projection where the
   destination slack permits it. Keep the total requested expert bytes and
   ordering identical.
5. **In-flight demand pieces:** 1, 2, 4, 8, 16. Do not include 32 unless the
   workload has at least 32 simultaneous pieces; otherwise it measures
   contention rather than useful queue depth.
6. **Backend:** persistent threaded `pread` versus demand-only Darwin AIO.

For each row, record:

- dispatch-to-all-pieces-complete;
- per-piece completion times and the slowest piece;
- `SsdReaders::Timing` queued/service/elapsed values;
- CPU time and voluntary/involuntary context switches;
- bytes read and whether any retries occurred;
- host physical footprint/swap delta;
- whether the GPU began consuming the staging buffer only after the measured
  completion point.

Use `fs_usage`/`iostat` only as corroborating evidence. They are useful for
confirming that the test is exercising file I/O, but their observation and
printing should not be inside the timed path.

### Acceptance rule for an I/O change

Adopt a change only when it improves the end-to-end target on the M4 Pro with
no quality or correctness change and no material increase in memory pressure:

- p50 dispatch-to-data-ready improves;
- p95 does not regress, or the change is explicitly justified as a tail-latency
  tradeoff;
- all bytes match the source, including the page-widened tail;
- a source truncated or modified during a read still fails through the existing
  retry/check path;
- read-ahead remains preemptible by demand and cannot delay a now-batch;
- repeated runs show the result outside the A/B spread.

## Recommended implementation order

1. Replace the hard-coded `kPageBytes` with a cached runtime page-size helper;
   add one-time staging-pointer/length alignment validation.
2. Add a runtime-only source descriptor and test `F_RDAHEAD = 0`; preserve the
   existing descriptor if sequential restore regresses.
3. Instrument batch-level dispatch-to-ready timestamps without slot-trace
   formatting.
4. Interleave 256/512/1024 KiB and 1/2/4/8/16 in-flight trials; keep the
   current 512 KiB/16-reader settings unless the M4 data says otherwise.
5. Prototype demand-only AIO behind a feature flag and compare it with the
   persistent `pread` baseline. Keep it out of read-ahead until its lifetime,
   cancellation, retry, and priority semantics are proven.
6. Only after the above, consider a separate QoS policy for speculative reads.

## Sources and local code inspected

### Apple/XNU

- [Apple file-system performance tips](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/FileSystem/Articles/FilePerformance.html)
- [Apple arm64 porting guidance](https://developer.apple.com/documentation/Apple-Silicon/addressing-architectural-differences-in-your-macos-code)
- [Apple `fcntl(2)`](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/fcntl.2.html)
- [Apple `pread(2)`/`preadv(2)`](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/pread.2.html)
- [Apple `aio_read(2)`](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/aio_read.2.html)
- [XNU `bsd/sys/fcntl.h`](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/fcntl.h)
- [XNU `bsd/kern/kern_descrip.c`](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_descrip.c)
- [XNU `bsd/vfs/vfs_vnops.c`](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/vfs/vfs_vnops.c)
- [XNU `bsd/kern/kern_aio.c`](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_aio.c)
- [XNU arm64 `vm_param.h`](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/arm/vm_param.h)

### Splash

- `/private/tmp/splash-t10a-slot-trace/runtime/model/WeightSource.cpp:23-58`
- `/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:219-226, 970-1034, 1118-1145, 1568-1580`
- `/private/tmp/splash-t10a-slot-trace/runtime/model/SsdReaders.cpp:81-280`
- `/private/tmp/splash-t10a-slot-trace/runtime/metal/MetalBackend.mm:1830-1891`
