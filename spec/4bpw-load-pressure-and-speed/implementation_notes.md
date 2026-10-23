# Research and handover log

Current scope: documentation/research only, per the user's 2026-10-23 stop-coding
instruction. The D1 amendment at the end of this log corrects historical
reserve, context-capacity, pressure and speed-gate interpretations. Read it
before treating any earlier completion/infeasibility statement as current.

## 2026-10-22 — Scope and authorization

User requested investigation and specifications only for 4-bit loading pressure
and decode/prefill improvement; diagnostic code was explicitly allowed.
Completed the AGENTS.md interview and received explicit scope confirmation
before creating this folder. Confirmed 20,000 total conversation tokens,
ordinary desktop applications remaining open, memory first, actual hot-weight
locks retained, forced chat loading with a warning, exact logits/same-seed
output, no speculation and no KV quantization. User subsequently reiterated
no quality loss and thorough decode/prefill research; the exactness requirement
was reaffirmed without relaxation.

No engine, kernel, CLI, server, test, model, reference checkout, OS setting or
existing spec was edited. All diagnostic sources/executables were created
outside the repository; their readable sources and raw observations are
archived here as research evidence. No model/GUI process was killed or left
running. No model download, Python harness or shared-target rebuild occurred.

## Baseline identity and environment

- Branch at investigation start: `stepwise-clean-3724c01`.
- Source HEAD: `c2b86f2de3d57b5e4bde6129a1b4e8b8476c42b8`.
- Pre-existing dirty files: CLI args, admission tests, linear shaders/dispatcher/
  tests, server files, and the existing `4bpw-long-context-ttft` notes/checklist;
  also unrelated untracked `scratch/` and `prefill-12k-20k-exact-research` files.
  Preserved them. See [environment.log](evidence/environment.log).
- The existing release CLI was copied to
  `/private/tmp/kaplumba-load-speed-research.DMsJxm/kaplumba-baseline` before use.
  SHA-256: `e7e8bfbd06c03f729dcd0f902e0ffa9bef0345ca82a517c1f6c9ace540350745`.
  Its build time was 2026-10-22 17:08 local. Exact correspondence to every dirty
  source file was not established; this is an identified diagnostic binary,
  not a new reproducible source-build baseline.
- Model: `~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020`.
  EXL3 4 bpw MCG column-major layers / 8 bpw head. Manifest/config hashes and
  manifest BLAKE3 identity are in
  [checkpoint-identity.log](evidence/checkpoint-identity.log).
- M4 Pro, 20 GPU cores, 25,769,803,776 B = 24 GiB RAM, 16,384 B pages.
  macOS 27.0 build 26A5425a, Darwin 27.0.0, installed macOS SDK 27.0.
  `rustc 1.95.0-nightly (c04308580 2026-02-18)` / LLVM 22.1.0.
- Actual Metal query: recommended working set 24,117,248,000 B (22.46 GiB),
  max buffer 14,302,248,960 B, initial allocated size 81,920 B; see
  [device.log](evidence/device.log). `iogpu.wired_limit_mb=23000`; POSIX user and
  global user wire limits each 19,585,050,869 B. These are different limits and
  neither a recommended working set nor a wire limit guarantees desktop fit.
- No inherited `KAPLUMBA_*`, `MTL_*` or `AGX_*` setting was found in the initial
  shell. Diagnostic env changes are listed below. `gpuq status` preceded each
  model run; engine locking serialized all model and model-free Rust probes.

## Fresh checkpoint byte ledger

Read only safetensors headers using system Ruby/JSON. The classifier matches
the current text/vision prefix boundary. Source:
[header_inventory.rb.txt](evidence/header_inventory.rb.txt); output:
[header-inventory.json](evidence/header-inventory.json).

| Item | Bytes |
|---|---:|
| All shard files including headers | 20,041,550,532 |
| All tensor payload, as loader reports | 20,041,212,740 |
| Selected text payload | 18,889,725,668 |
| Excluded vision payload | 1,151,487,072 |
| Cold BF16 embedding | 2,818,572,288 |
| 410 layer trellis payloads | 14,643,363,840 |
| K8 head trellis payload | 1,409,286,144 |
| All hot trellis payload | 16,052,649,984 |
| Other selected tensors / copied arena payload | 18,503,396 |
| Unique page-rounded layer lock ranges | 14,650,048,512 |
| Unique page-rounded head lock ranges | 1,409,302,528 |
| Required unique hot lock set | 16,059,351,040 |
| Misaligned selected packed payload | 0 |

The checkpoint has separate embed, head, two text and vision shard files.
The hot-page increase over packed payload is only 6,701,056 B. The header and
live loader census agree; neither suggests a second model-sized weight copy.
“15 GB” describes the hot packed set approximately; the disk files, logical
text selection, registered Metal sizes and physical working set are distinct.

## Fresh live observation: pressure during load, no new swapping

Instrumentation: an external C sampler compiled against installed public SDK
headers, [memwatch.c.txt](evidence/memwatch.c.txt). It records Mach host counters,
native `vm.swapusage`, the OS pressure level and official `proc_pid_rusage` for
the timed child. Sampling period is 100 ms with three seconds idle before and
after. Host counters may be cached/rate-limited and activity can occur between
samples; maxima are observed maxima, not continuous true peaks. The pressure
counter is an OS observation; no Activity Monitor screenshot/color was captured.

Two serialized commands used the same copied CLI, checkpoint and
`KAPLUMBA_CONTEXT_LIMIT=20000`:

1. Normal one-shot load, prompt `Explain why the sky is blue.`, one greedy
   token. Admission rejected it before payload mapping. It was an intentional
   control and exited 1. See [admission.log](evidence/admission.log) and
   [admission.csv](evidence/admission.csv).
2. Ordinary `--chat`, with only `/exit` on stdin. Added
   `KAPLUMBA_LOAD_PROFILE=1 KAPLUMBA_LOAD_TRACE=1` for startup labels. No user
   prompt, conversation prefill or generated reply occurred. Model warmup still
   ran. Chat itself requested forced loading, with no no-pin/resident-arena
   override. It loaded, warned about partial locking, then exited normally.
   See [chat-load.log](evidence/chat-load.log) and
   [chat-load.csv](evidence/chat-load.csv).

Both used `scripts/gpuq try --` and `/usr/bin/time -l`. No overlapping holder was
observed; no heavy Instruments recorder or benchmark process was running.
Firefox, Codex, terminal and other normal desktop processes remained open.

| Observation | Before chat load | During chat load | After model exit |
|---|---:|---:|---:|
| OS pressure level | 1 | maximum 2 | 1 |
| System wired pages | 223,931 | maximum 1,215,411 | 224,335 |
| System wired GiB | 3.42 | maximum 18.55 | 3.42 |
| Compressor pages | 65,792 | maximum 172,311 | 166,642 |
| Compressor GiB | 1.00 | maximum 2.63 | 2.54 |
| Global Swapouts | 191,330,300 | unchanged | unchanged |
| Native swap-used bytes | 2,035,482,624 | unchanged | unchanged |

Compressor growth at the observed maximum was 1,745,207,296 B = 1.63 GiB.
Warning pressure was sampled from elapsed 16.18 to 18.06 seconds, within the
load/warmup process interval (including the three-second idle lead-in).
The wire maximum occurred at 17.02 seconds. The admission-only control stayed
at pressure 1 and also had no swap-out/usage movement.

Actual loader results:

```text
requested_page_bytes   16,059,351,040
locked_page_bytes      15,885,893,632
failed_page_bytes         173,457,408
evictable_page_bytes      173,457,408
failure                errno=35 EAGAIN / Resource temporarily unavailable
arena_bytes                18,503,396
alignment_copies                    0
registered_weight_bytes 16,077,854,436
mapped_embedding_bytes   2,818,572,288
alloc_ms                            3
read_and_convert_ms                24
load_ms                        14,354
time_real_s                     15.04
```

The requested locks exceed completed locks by 165.42 MiB. CLI warning-and-
continue works as selected by the user; this run cannot pass complete-residency
or green-pressure acceptance. The copied arena time does not price pinning,
layer construction or warmup. The CLI's `19k context` display is integer
formatting of the selected 20,000-token limit, not evidence of a smaller limit.

`/usr/bin/time -l` reported only **618,279,128 B charged peak footprint** for
this process while the sampled process RSS reached 16,282,370,048 B and the
system wire maximum approached 20 GB decimal. Clean shared hot-weight backing
is not fully represented by that charge. Conversely, RSS and registered Metal
resource totals also cannot be blindly added to the lock set. This is a concrete
reason not to judge this model against charged footprint or arena bytes alone.
`time`'s `0 swaps` field is not the new-swap proof; the independent global
Swapouts and swap-usage observations establish the narrower no-new-swap result.

Interpretation: startup removes about 15 GiB of hot pages from the pageable
pool while desktop/system demand remains. Compression and warning pressure
appear without a long KV cache. This is consistent with displacement of other
pageable memory, not evidence that successfully locked clean weights themselves
swapped. The exact split among background applications is unmeasured; global
counters cannot attribute each compressed page to a particular process.
New swap growth was **not reproduced**. Longer inference/desktop reactivation
may cause it, but that remains a qualification task rather than an asserted
measurement.

## Current allocation geometry and small negative probes

A temporary Rust executable linked the same latest prebuilt release engine/
kernel rlibs, and called the real public admission/scratch constructors without
loading weights. Its C self-snapshot helper used SDK `task_vm_info_data_t`, not
a guessed Rust layout. Sources: [inventory.rs.txt](evidence/inventory.rs.txt),
[memsnapshot.c.txt](evidence/memsnapshot.c.txt). Full output:
[inventory.log](evidence/inventory.log).

| Context | Default bounded-history KV B | Legacy KV B | Current estimate B, including reserves |
|---:|---:|---:|---:|
| 1,024 | 922,992,640 | 922,992,640 | 23,272,290,600 |
| 2,048 | 1,006,919,680 | 1,845,985,280 | 23,356,217,640 |
| 8,192 | 1,510,481,920 | 2,349,547,520 | 23,877,311,524 |
| 16,384 | 2,181,898,240 | 3,020,963,840 | 24,607,001,404 |
| 20,000 | 2,478,265,600 | 3,317,331,200 | 24,933,226,792 |

At 20k, transition peak is 2,627,531,152 B. At the current 32k default, KV is
3,524,730,880 B and the full estimate is 26,063,660,092 B, exceeding total
physical RAM. The live 20k admission control saw about 10.82 GB of its defined
reclaimable supply and returned `safe_context=0`. That guard result alone is
not proof of the physical peak; it includes a 6,227,702,580 B reserve (1 GiB plus
20% of physical RAM) and uses an imperfect supply formula.

Scratch owned-buffer lengths: 7,640,360 B at 2 rows, 13,197,208 B at 16 rows,
476,401,432 B at 1024 rows. Dropping each returned the Metal allocation query to
baseline. This only verifies constructor buffer sizes/lifetime in a model-free
probe; these untouched allocations are not a measured real prefill resident
peak. The 20k working-set subtotal in the plan is arithmetic, not a full-model
20k measurement. Bounded sliding history already saves 839,065,600 B over the
legacy layout; neither is a new optimization from this research.

Warm-cache pipeline-only probe:

| Probe | Built PSOs / distinct names | End charged footprint B | Metal allocated B |
|---|---:|---:|---:|
| Existing construction | 267 / 251 | 21,136,056 | 1,785,856 |
| Outer autorelease pool | 267 / 251 | 21,103,288 | 1,785,856 |

Logs: [pipelines-a1.log](evidence/pipelines-a1.log),
[pipelines-b1.log](evidence/pipelines-b1.log). A single warm-cache A/B with a
32 KiB footprint difference does not explain multi-GiB pressure or establish a
pool speedup. Build times differed with cache state; do not compare them as
performance. A cold compiler-service peak remains unmeasured. Existing encoder
creation already drains a local autorelease pool (`encoder.rs:356`).

## Source findings that constrain future work

Paths/lines refer to the investigation working tree; recheck after any merge.

- `crates/cli/src/main.rs:80` auto-enters chat on a bare terminal command;
  `:120` passes `arguments.chat` as force-load. `crates/server/src/worker.rs:441`
  uses the non-forced loader. These are distinct policies, and the user chose
  to retain forced chat loading with a warning.
- `crates/engine/src/model.rs:5034` acquires the engine GPU lock before
  inspection. `:5067` applies the admission/pin preflight for >=4 bpw.
  `:5131` loads weights; `:5325` calls warmup. Startup includes real GPU forwards
  and cache resets (`:5372`), not just file reads.
- `crates/engine/src/weights.rs:1095` maps trellises by default;
  `:2196` uses read-only `MAP_SHARED`; `:2231` page-rounds individual tensor
  resources. `:1241` pins the selected hot pages; `:80` includes the head.
  `model.rs:4906` forces sparse embedding for checkpoint models and excludes
  its full view from the residency set. Earlier private-map/full-shard/full-
  embedding bugs are already addressed in this tree.
- `weights.rs:1659` returns only arena capacity from `resident_bytes`;
  `model.rs:7013` uses it in `allocated_bytes`/breakdown. That is allocation
  bookkeeping, not the required 16 GB mapped hot set. Correct the budget
  interpretation/census, not the physical truth to match an old test.
- `admission.rs:115` sums textual free/inactive/purgeable counters; `:173`
  adds 20% physical headroom and a fixed 1 GiB allowance. Both demand policy
  and supply uncertainty must remain explicit.
- `model.rs:957` enables bounded sliding history by default for supported
  shapes; this checkpoint's 32 query / 16 KV / dim256 sliding layers qualify.
  `gpu_cache.rs:22` starts full KV at 512 and sliding KV at 2. Growth/reset
  is sequential by layer; historical comments about multi-GB whole-model
  doubling are not a measurement of the current implementation.
- `model.rs:4381` owns the fixed scratch; `:6953` grows it on demand.
  `raw`/attention-pass lifetime reuse and a pointwise activation alias are
  bounded candidates, with at most ~106 MiB combined declared savings before
  proving safety. They cannot remove a multiple-GiB physical deficit alone.
- **Chat prefill route:** `chat.rs:899` calls `forward_buffer_into_vec`;
  `model.rs:5983` creates its encoder and changes its cap only for Q=1. Ordinary
  chat Q>1 therefore inherits the general 50 default. The explicit 1024
  prefill override is in one-shot `generate.rs:1037`. Recent TTFT notes that
  infer this override controls ordinary `ChatSession` prefill are not supported
  by the current call graph. Verify actual counters instead of repeating that
  assumption.
- **Deferred decode route:** `model.rs:5566` makes profiling disable deferral;
  `:5582` changes normal deferred sparse decode's cap to the constant 500.
  Thus setting a decode env cap or profiling a step does not prove the same
  buffer schedule ran in normal steady state. `encoder.rs:229`'s old “~360
  dispatches” comment also needs actual dispatch-count corroboration.
- `crates/engine/tests/probe_shared_weights_footprint.rs:83` collects a global
  wire value but never asserts it; `:100` panics solely because a sabotage flag
  was present. Its parser can produce zero for unrecognized output. This does
  not prove execution-time unwiring. Some ignored `weight_residency.rs` tests
  require the obsolete arena layer/head policy. No fresh product-test coverage
  claim was made from these tests and none was changed in this drafting task.

## Decode and prefill research triage

Read the following existing evidence before spending more GPU time. Historical
results retain their own limitations; they are not this session's baseline:

- `spec/4bpw-long-context-ttft/evidence/forced-prefill-profile.log:57`: 27 rendered
  rows, ~1.43 s total, ~97.4% in projection families on the older K4 route.
  This motivates small-query GEMM/row work; it does not diagnose current
  long-query prefill. The latest notes record 6.31% weighted synthetic SIMD-row
  gain and forced 563–578 ms short-turn diagnostics with other candidates;
  full-model/memory qualification remains open.
- `spec/4bpw-decode-15_8/implementation_notes.md:760`: exact QKV grouping is
  an existing opt-in candidate. `:866` and `:926` record forced noisy screens,
  not an accepted 15.8 tok/s result. Actual SUH magnitudes and missing-V full
  layers must be respected; equal signs alone cannot justify transform reuse.
- `spec/4bpw-hardware-decode-feasibility/spec.md`: current K4 captures show
  high instruction-limiter percentages, ~34–40% occupancy and no reported
  spills on sampled projections. A limiter is not ALU utilization or a
  removable fraction. Its notes reject the two-word activation-load rewrite
  as neutral/slower and record a memory-heavy trace recorder.
- `spec/4bpw-decode-15_8/implementation_notes.md:591,661,693,730`: exact word
  exchange, private-storage duplication, packed MCG arithmetic and MCG LUT
  experiments were rejected. Do not present them as untested easy wins.
- `spec/decode-20tps-large-gain-research/second_audit.md`: fast/strict compiler
  choices and even source load rescheduling changed raw FP bits. Its positive
  quad-sharing fixture concerns a different K3 fused family; it is not a K4
  speed result. No strict-math baseline substitution is permitted here.
- `spec/prefill-12k-20k-exact-research/results.md`: the ~4% long-prompt result
  is for **Gxma-repacked K3**, with sparse repetitions at 16k/20k. Do not call
  that a measured K4 optimization or transfer its tok/s into this spec.

Concrete ordering: remove demonstrated physical overhead; measure ordinary
submission behavior; qualify existing exact K4 small-row/transform/grouping
candidates; then choose one long-query GEMM or long-history attention change
from a measured critical-path budget. There is no claimed new application
speedup in this drafting task. Full 20k inference and a fresh valid speed
baseline were not run.

## Read-only reference and primary-source provenance

Verified checkouts exist; none was changed or ported during this work:

- `reference/llama.cpp` @ `3d65c90d04d337e88f2b1f7f0061f40a5324e662`:
  `src/llama-mmap.cpp:482–520` shared mapping with bounded lazy/prefetch ranges,
  `:694–735` real lock/warning behavior. These support preserving clean shared
  backing and explicit cold ranges. Its wire-limit suggestion is not adopted.
- `reference/omlx` @ `3f2d07e8dff257119329e0a2e9821df81182f05d`:
  `omlx/patches/qwen35_verify_qmm.py:373–470` small-row simdgroup tile morphology;
  `omlx/custom_kernels/bonsai/csrc/quantized.h:1–65` quantized vector operations.
  This checkout uses other quantization arithmetic; it is not an exact EXL3
  implementation to copy. Any tile scheduling idea still needs local raw-bit
  and application A/B checks.
- `/tmp/kaplumba-refs/exllamav3` @
  `a3bfbfd0d3c0cea67815146a19fcd2bb3f84709a`:
  `exllamav3/exllamav3_ext/quant/codebook.cuh:54–84` MCG half-add behavior.
  This informs the exact rounding boundary; CUDA-specific staging is not
  evidence of M4 speed. The path is temporary and must be rechecked later.
- [Apple Activity Monitor memory guide](https://support.apple.com/guide/activity-monitor/view-memory-usage-actmntr1004/mac):
  pressure incorporates several system factors; swap-used is a separate
  observation. It supports the distinction in the user's clarified symptom.
- [Apple recommended working set](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize):
  an approximate performance threshold, not a system-wide no-swap guarantee.
- [Apple residency-set documentation](https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets):
  resource residency is distinct from logical allocation and POSIX lock policy.
- [Apple XNU VM statistics](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/vm_statistics.h):
  raw Mach free includes speculative pages. [Apple's vm_stat source](https://github.com/apple-oss-distributions/system_cmds/blob/main/vm_stat/vm_stat.c#L126)
  subtracts speculative pages for the textual free field.
  [XNU host implementation](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/kern/host.c#L816)
  computes the external counter from pageable external queues. Do not add
  inactive/external/speculative counters as independent available pools.

External sources were checked on 2026-10-22. The installed SDK is the authority
for diagnostic struct layouts on this macOS version. A generic reference proves
a possible technique, not correctness, quality, green pressure or speed here.

## Reproduction commands

The retained `*.txt` sources are diagnostic source text, not product code or
new runtime dependencies. Copy to a new temporary directory before compiling.

```sh
kaplumba_research_tmp=$(mktemp -d /private/tmp/kaplumba-load-speed-repro.XXXXXX)
kaplumba_research_model="$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020"
cp spec/4bpw-load-pressure-and-speed/evidence/memwatch.c.txt "$kaplumba_research_tmp/memwatch.c"
xcrun clang -O2 -Wall -Wextra "$kaplumba_research_tmp/memwatch.c" -o "$kaplumba_research_tmp/memwatch"
cp target/release/kaplumba "$kaplumba_research_tmp/kaplumba-baseline"
shasum -a 256 "$kaplumba_research_tmp/kaplumba-baseline"

scripts/gpuq status
scripts/gpuq try -- env KAPLUMBA_CONTEXT_LIMIT=20000 \
  "$kaplumba_research_tmp/memwatch" "$kaplumba_research_tmp/admission.csv" -- \
  /usr/bin/time -l "$kaplumba_research_tmp/kaplumba-baseline" \
  --model "$kaplumba_research_model" --prompt 'Explain why the sky is blue.' \
  --max-new-tokens 1 --temperature 0 --metrics \
  > "$kaplumba_research_tmp/admission.log" 2>&1
# Exit 1 was the observed admission-control outcome, not a GPU-busy outcome.

scripts/gpuq status
scripts/gpuq try -- env KAPLUMBA_CONTEXT_LIMIT=20000 \
  KAPLUMBA_LOAD_PROFILE=1 KAPLUMBA_LOAD_TRACE=1 \
  "$kaplumba_research_tmp/memwatch" "$kaplumba_research_tmp/chat-load.csv" -- \
  /usr/bin/time -l "$kaplumba_research_tmp/kaplumba-baseline" \
  --model "$kaplumba_research_model" --chat --max-new-tokens 1 \
  --temperature 0 --metrics > "$kaplumba_research_tmp/chat-load.log" 2>&1 <<'INPUT'
/exit
INPUT
# Exit 75 means GPU busy: do independent work and retry, never start another model.

cp spec/4bpw-load-pressure-and-speed/evidence/header_inventory.rb.txt "$kaplumba_research_tmp/header_inventory.rb"
ruby "$kaplumba_research_tmp/header_inventory.rb" "$kaplumba_research_model"
```

Original model-free Rust build (the exact rlibs are hashed in environment.log):

```sh
kaplumba_research_tmp=/private/tmp/kaplumba-load-speed-research.DMsJxm
xcrun clang -O2 -Wall -Wextra -c "$kaplumba_research_tmp/memsnapshot.c" \
  -o "$kaplumba_research_tmp/memsnapshot.o"
rustc --edition=2024 -C opt-level=2 -L dependency=target/release/deps \
  --extern kaplumba_engine=target/release/deps/libkaplumba_engine-66d30c7b74c97394.rlib \
  --extern kaplumba_kernels=target/release/deps/libkaplumba_kernels-d70f2f760a87f5bf.rlib \
  --extern metal=target/release/deps/libmetal-d22e33f0cbce8b3f.rlib \
  -C link-arg="$kaplumba_research_tmp/memsnapshot.o" \
  "$kaplumba_research_tmp/inventory.rs" -o "$kaplumba_research_tmp/inventory"
scripts/gpuq status
scripts/gpuq try -- "$kaplumba_research_tmp/inventory" inventory "$kaplumba_research_model"
scripts/gpuq status
scripts/gpuq try -- "$kaplumba_research_tmp/inventory" pipelines unused
scripts/gpuq status
scripts/gpuq try -- "$kaplumba_research_tmp/inventory" pipelines unused pool
```

The original temporary directory is not a durable artifact. To rebuild later,
copy archived source text and use newly frozen matching rlibs/a separate Cargo
target if a build is necessary. Stale rlibs coexist in `target/release/deps`:
linking the other Metal artifact produced a colliding `StableCrateId`; the
listed `d22e...` artifact matches this engine/kernel pair. The pipeline-audit
API is `audit_line()`, not the stale documentation's `snapshot()`.

## Evidence validation and remaining gates

The independent Ruby consistency checker recognized all required columns and
successful OS observations, checked monotonic phase sampling, unchanged swap
counters, load-warning versus normal control, partial-lock reconciliation and
header/loader agreement. Source and output are retained in `evidence/`.
Two changed-record controls failed through its ordinary assertions:

- Replacing recorded warning levels with normal failed with
  `observed OS warning pressure missing`.
- Removing one page from the successful-lock count failed with
  `requested/locked/failed byte reconciliation failed`.

Restored records passed again. These mutations validate the research reader's
sensitivity only. They are not engine/kernel sabotage tests, product test
coverage, a full 20k fit result, or proof of any speed improvement. Future
implementation must mutate the actual selected product path before claiming
its coverage. No existing product test suite was run because product code was
unchanged and several relevant ignored checks are known to describe old policy.

Documentation/evidence consistency, local-link checks, whitespace verification,
commit identity and cleanup are recorded below as they complete. Implementation
was subsequently authorized by the user on 2026-10-22; task status is maintained
in `tasks.md`.

### Documentation audit

Verified the four required documents and their required sections, every local
Markdown link, R1–R10 requirement mapping, and the ordered unchecked T1–T18
checklist. Re-ran the raw-evidence consistency checker and Ruby syntax checks.
The product source/test suite was not changed or rebuilt for those checks.
Pre-existing tracked diff SHA-256 before staging this folder:
`62b6013e8a7c9181f29e268af00a5963e1eea3fb62f172f0182579f14fed9650`.

D0 research/specification commit: `e52ca221` (`docs: add
spec/4bpw-load-pressure-and-speed D0`), containing only this new spec folder.
Staged whitespace checks passed. Rechecked the pre-existing tracked diff after
that commit: identical SHA-256 to the value above. Archived diagnostic sources
and observations were compared byte-for-byte with the tested originals before
removing the owned temporary directory, copied binary and compiled probes.
Final GPU status at D0: no live holder, queue zero. No product implementation
was performed during D0. T1 implementation began after explicit user
authorization; subsequent entries record implementation results.

## 2026-10-22 — T1 unique hot-backing census

Implemented `WeightPlacementCensus` fields for page-rounded mapped hot/cold
tensor ranges, their overlap, the full retained shard-map address space, copied
payload, arena capacity, unique successful lock pages, and unique mapped backing
passed to the GPU residency set. The source interval union is grouped by shard;
Metal mapped views are unioned by their `contents()` address ranges so aliases do
not inflate the registered-byte total. `TextModel::allocated_bytes()` and
`allocation_breakdown()` now report registered unique weight backing instead of
only the arena. `TextWeights::resident_bytes()` remains as a documented arena
capacity accessor for legacy callers.

Cold embedding views remain excluded from GPU residency. When a cold view shares
the same Metal page-view object with a packed hot tensor, the resource is marked
hot and stays registered; the census reports the hot/cold page overlap instead
of silently dropping the hot page. This case is covered by a small real Metal
fixture.

Replaced `weight_residency.rs` checks that incorrectly rejected mapped layer and
head trellises and assumed the allocation breakdown equaled arena capacity. New
checkpoint-header assertions use the recorded Gxma 4-bit totals: 20,041,212,740
payload bytes, 18,889,725,668 text bytes, 2,818,572,288 embedding bytes, and
16,059,351,040 selected unique hot pages.

Validation commands and results:

- `cargo test -p kaplumba-engine --lib weights::tests:: -- --test-threads=1` —
  32 passed, 1 ignored.
- `cargo test -p kaplumba-engine --test weight_residency --no-run` — passed.
- `cargo test -p kaplumba-engine --test weight_residency -- --test-threads=1` —
  1 passed, 5 ignored.
- With `KAPLUMBA_TEST_MODEL` set to the installed Gxma 4-bit directory,
  `cargo test -p kaplumba-engine --test weight_residency gxma4_checkpoint_header_census_matches_the_recorded_page_totals -- --ignored --exact` — passed without loading the model.
- Deliberately disabled interval merging, then ran
  `weights::tests::placement_census_deduplicates_hot_alias_with_cold_page_overlap`.
  It failed in the real lock accounting path with `PinFailed: requested 32768,
  locked 16384`; restoring interval merging returned the test to passing.
- The full model census test is present and compiles but was not run: immediately
  before the trial `scripts/gpuq status` showed only 1.0 GiB top-unused, below
  the repository's 14 GiB load threshold. Existing D0 live measurements remain
  the source for actual process lock totals; T3/T9 will re-run OS observations
  when a valid model trial is available.

T1 implementation commit: `b598bf87` (`spec/4bpw-load-pressure-and-speed: T1
unique hot backing census`). The task checklist was updated with this hash in a
follow-up documentation commit.

## 2026-10-22 — T2 calibrated memory supply (`d0c1ff42`)

Admission now uses the parsed `top -l 1 -n 0` PhysMem `unused` amount as its
supply estimate. The previous vm_stat sum of free + inactive + purgeable was
removed because these are distinct/overlapping classifications rather than a
valid reclaimable-memory sum. vm_stat page size, free, speculative, inactive,
purgeable, file-backed, anonymous and compressor amounts are retained as
separate diagnostics; startup demand (weight backing + initial KV + reserve) is
reported separately from requested-context/transition peak. `top` scaled values
are parsed with checked integer arithmetic for K/M/G/T. Malformed or unavailable
host snapshots still reject ordinary loads; forced interactive loads continue
with an explicit unreliable-forecast warning. With a valid snapshot, existing
forced low-supply warnings and partial-lock behavior remain intact.

Primary-source check: XNU `vm_statistics.h` says Mach `free_count` includes
speculative pages, while macOS `vm_stat` text subtracts them; do not subtract
speculative twice. XNU documents that memorystatus/pressure available-memory
metrics are distinct from raw VM page classifications, so the implementation
does not synthesize an undocumented macOS availability formula from them:
[vm_statistics.h](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/vm_statistics.h),
[memorystatus_notify.md](https://github.com/apple-oss-distributions/xnu/blob/main/doc/vm/memorystatus_notify.md),
[memorystatus.md](https://github.com/apple-oss-distributions/xnu/blob/main/doc/vm/memorystatus.md).

Validation:

- `cargo test -p kaplumba-engine --lib admission::tests:: -- --test-threads=1` —
  14 passed, 1 ignored (checkpoint-header integration requires model path).
- `cargo test -p kaplumba-cli --bin kaplumba` — 25 passed.
- Mutation proof: changed the M multiplier from 1024² to 1024³; the unit parser
test failed with expected 580,911,104 and observed 594,852,970,496. Restored and
reran the suite successfully.
- Mutation proof: removed caller-requested force propagation; the force-policy
test failed at `force_load_enabled_for(None, true)`. Restored and reran the suite
successfully.
- `rustfmt --edition 2024` on the three touched Rust files; staged diff passed
  `git diff --cached --check`.
- No full model run: `scripts/gpuq status` reported 0.3 GiB top-unused and
  1,901 MiB existing swap, below the repository's 14 GiB pre-load threshold.
  The T2 actual-full-model/forced-snapshot check remains part of later lifecycle
  acceptance; no model instance was started.

T2 source files: `crates/engine/src/admission.rs`,
`crates/engine/src/model.rs`, `crates/cli/src/main.rs`. Tests used the normal
Rust test harness and did not instantiate the checkpoint.

## 2026-10-22 — T3a lifecycle instruments (`8093722b`)

Corrected two proof defects in the older memory tests. Mach `free_count`
includes speculative pages, while inactive/purgeable/speculative and other
classes must not be folded into an additive system supply. The test now reports
them independently and does not compare one child process's peak footprint to
that invented supply. `ru_maxrss`/`phys_footprint` parser checks remain
process-local instrument checks only. The 100 ms external lifecycle trace is
the source for system pressure, wire/compressor deltas and swap observations.

Added opt-in `KAPLUMBA_LOAD_TRACE=1` cumulative phase records in
`model.rs`: GPU lock acquisition, checkpoint inspection/verification, memory
admission/pin preflight, payload mapping/copy/pinning, layer graph construction
and validation, warmup, and ready. No normal output changes when the flag is
unset. Existing layer trace markers remain available. A new frozen-binary run
is still required to validate marker output and associate phase durations with
the current implementation.

Replaced the `footprint`/`memory_pressure` parser in
`probe_shared_weights_footprint.rs`, which silently converted missing and
unknown observations to zero and used an unconditional sabotage panic. The
probe now reads the published `host_statistics64` wire counter directly around
a touched 64 MiB shared Metal buffer. Normal run observed `delta=0 pages` and
passed (background tolerance 256 pages). With `KAPLUMBA_SABOTAGE_WIRED_WEIGHTS=1`,
real `mlock` changed the host counter by 4,093 pages; the ordinary assertion
failed with `unexpectedly increased ... delta=4093 ... tolerance 256`. After the
mutation run, the normal probe passed again. This is an OS-observed page change,
not a synthetic panic.

Validation:

- `cargo test -p kaplumba-engine --test memory_proof -- --test-threads=1` —
  4 passed, 1 ignored (full checkpoint proof; see T3b).
- `cargo test -p kaplumba-engine --test probe_shared_weights_footprint --no-run`
  — pass.
- `cargo test -p kaplumba-engine --test probe_shared_weights_footprint --
  --exact --nocapture --test-threads=1` — pass, observed zero wired-page delta.
- Same probe with `KAPLUMBA_SABOTAGE_WIRED_WEIGHTS=1` — expected failure in the
  ordinary OS-counter assertion at +4,093 pages; reran the unsabotaged test and
  it passed.
- Archived trace validator passes on
  `evidence/chat-load.csv`/`admission.csv` and the real loader log. Its lock
  mutation fails at requested/locked/failed reconciliation; its omitted-pressure
  mutation fails at observed OS warning pressure. Source:
  `evidence/validate_evidence.rb.txt` (the original temporary path was cleared).
- No new full-model run: GPUQ reported 1.3 GiB top-unused, below the 14 GiB
  model-load threshold. T3b remains open. The archived diagnostic predates T1/T2
  and its prebuilt binary was not tied to every source file, so it is historical
  evidence, not current acceptance evidence.

## 2026-10-22 — T3b lifecycle evidence validator (`59112baf`)

`evidence/validate_evidence.rb.txt` now parses the exact seven cumulative load
markers emitted by T3a and rejects missing, repeated, reordered, or nonmonotonic
phases. `require-phases` mode also validates a `run_identity.json` record: source
repository/commit, saved source-diff path and SHA-256, binary path and actual
SHA-256, checkpoint manifest path/hash, model path, and UTC capture time. It
checks the source commit exists in the stated repository, hashes the saved diff
and binary, and verifies the installed manifest against both recorded hashes.
The historical-evidence mode still checks the archived D0 trace, but warns that
a trace without T3a phase markers is not T3c acceptance evidence.

Added `evidence/validate_evidence_test.rb.txt`, which builds a temporary fixture
and invokes the real validator. Valid phase/OS/identity/lock data is accepted;
mutations to missing phase, phase order, OS return code, source commit, binary
hash, and lock accounting each fail at their corresponding assertion. The test
uses the system Ruby 2.6-compatible APIs and does not alter the archived CSV or
log.

Validation:

- `ruby -c` on both validator files — syntax OK.
- `ruby spec/4bpw-load-pressure-and-speed/evidence/validate_evidence_test.rb.txt`
  — passed; all six failure mutations were detected and the clean fixture was
  accepted.
- `ruby spec/4bpw-load-pressure-and-speed/evidence/validate_evidence.rb.txt
  spec/4bpw-load-pressure-and-speed/evidence` — historical trace checks passed
  with an explicit warning that it lacks T3a phase records and cannot pass T3c.
- No new checkpoint lifecycle run was attempted; `scripts/gpuq status` remained
  around 1.1 GiB top-unused, below the 14 GiB threshold.

## 2026-10-22 — Forced-load authorization and evidence-gate correction

The user explicitly instructed: “do no care about meory form OS just force
load.” This supersedes T3c's previous requirement that the top-reported free
memory exceed 14 GiB for the single requested diagnostic. It does not waive
GPUQ's single-process lock, and it does not make a pressure or swap failure an
acceptance pass. Immediately before this update, `top` reported 321 MiB unused
and `vm.swapusage` reported 1,877.19 MiB already used. The forthcoming trial
must therefore separate this pre-existing swap allocation from changes during
the run.

Corrected `validate_evidence.rb.txt`: pressure levels are outcomes, not required
to be warning level 2, and lock accounting accepts either complete or partial
locking while requiring at least some hot pages locked. This prevents a better
future result (normal pressure or complete locks) from being rejected. The
validator still requires successful OS sampling, phase coverage, unchanged swap
counters within each capture, consistent lock totals, and matching header and
loader hot-page byte totals.

Validation: `ruby spec/4bpw-load-pressure-and-speed/evidence/validate_evidence_test.rb.txt`
passed; all six sabotaged fixtures failed for their named assertions and the
valid fixture passed. `git diff --check -- spec/4bpw-load-pressure-and-speed`
passed. T3c remains pending; next steps are freeze identity, rebuild the
instrumented release binary, capture idle control, then one forced GPUQ trial.
The spec/plan/task authorization and validator correction were committed in
`2b319aa5`; the checklist records this correction commit.

## 2026-10-22 — T3c forced checkpoint lifecycle capture

Frozen release binary identity: `target/release/kaplumba`, SHA-256
`abdc481cf0754a5f39c46c5fd20030425e6418e1a9914327a6728ec0a9996960`. The
source commit is `fe2677a5cf10541928d706d7784836e11b209596`; the exact pre-run
tracked source diff is archived as `evidence/t3c/source.patch` with SHA-256
`d32a61fb4c6f9c80811949af0d77927621f965b2b493513af6e32b83eb18203d`. Checkpoint
manifest SHA-256 is
`bc1f12507843e63a2c0b6fd5c27829cf1a77922e0e6a397da78e61298d35ef46`. Full
identity is in `evidence/t3c/run_identity.json`.

Run command (GPU serialized):

```sh
printf '/exit\n' | scripts/gpuq try -- env KAPLUMBA_LOAD_TRACE=1 KAPLUMBA_LOAD_PROFILE=1 KAPLUMBA_CONTEXT_LIMIT=20000 /private/tmp/kaplumba-memwatch "$PWD/spec/4bpw-load-pressure-and-speed/evidence/t3c/chat-load.csv" - ./target/release/kaplumba --model "$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020" --chat
```

The user-authorized forced chat bypassed the admission estimate while ordinary
desktop applications remained open. Control pressure was 1. Load samples
included pressure levels 1 and 2; host wired pages peaked at 18.44 GiB and the
compressor at 2.89 GiB. At admission, top-unused supply was 457,179,136 B and
the 20k requested-context plan calculated `safe_context=0`; the loader emitted
the expected force warning. It nevertheless completed in 11.727 s. Cumulative
phase durations: verification 109 ms, admission/preflight 166 ms, mapping/copy/
pinning 10,392 ms, graph construction 434 ms, warmup 622 ms. The memory-mapping
phase dominates; it read 10.41 GiB from disk during the sampled run.

The loader locked all 16,059,351,040 requested unique hot-page bytes, with
`failed_page_bytes=0`; mapped placement reported 18,503,396 B arena and zero
alignment copies. The process unloaded cleanly. Swap usage was 1,968,373,760 B
(1,877.19 MiB) before and after; system swap-out pages did not change during the
capture. Thus the run reproduced warning pressure but not new swap growth. It
does not establish memory fit at 20k: no 20k prefill or sustained conversation
was run.

Monitor limitation: the per-process `proc_pid_rusage` readings peaked at only
0.51 GiB despite the 16.06 GB locked pages, so they are not credible as total
model footprint in this capture. The host-wide wired/compressor counters and
loader lock totals are the valid memory observations here; do not cite the
per-process value as a footprint.

Validation: release build `CARGO_BUILD_JOBS=1 cargo build --release -p
kaplumba-cli` passed (existing warnings only). The clean 6.3 s idle-control
capture and forced load both have successful OS counter return codes. The
`require-phases` validator passed against the raw T3c files, including phase
order, source/binary/checkpoint hashes, lock reconciliation, and swap-counter
stability. No quality/speed claim was made because this load-and-exit path
generated no tokens.

## 2026-10-22 — T4 hot/cold placement through first execution

Production placement code already satisfied the reviewed invariants, so no
engine behavior was changed. Strengthened the ignored Gxma checkpoint
integration assertion in `crates/engine/tests/weight_residency.rs`: on the full
model path, registered unique bytes must equal arena capacity plus the exact
16,059,351,040 B hot-page union. This detects a sparse embedding or unrelated
cold mapping entering GPU residency. The test also explicitly calls
`reset_caches()`, `warmup_decode()`, and `reset_caches()` again and checks that
the placement census is unchanged.

Mutation-sensitive results (raw test logs in `evidence/t4/`):

- Normal `no_copy_views_exclude_unrelated_pages_and_check_boundaries` passed.
  Replacing the tensor's rounded view with a whole-shard view failed the real
  assertion: 49,159 B exposed, expected 16,384 B (`full-shard-exposure-mutation.log`).
- Normal `sparse_residency_filter_excludes_only_the_selected_view` passed.
  Inverting the exclusion predicate failed its asserted view count, with the
  embedding included and only one of two non-embedding views left
  (`embedding-exclusion-mutation.log`). Both mutations were reverted, and both
  normal tests passed again afterwards.
- The checkpoint-backed `model_census_matches_the_gxma4_checkpoint_and_allocation_report`
  test passed through `scripts/gpuq try`. Its full model load, built-in warmup,
  explicit warmup/reset cycle, exact registered-byte assertion and test-scope
  unload all succeeded. The new exact condition is therefore exercised against
  the actual model's GPU residency census, not only the helper fixture.
- Unit checks passed for EOF and partial-page boundaries, nonzero/misaligned
  offsets, view reuse/disjoint ranges, EXL3 aligned-vs-realigned lock selection,
  embedding zero-copy/unpinned bytes, and bit-identical BF16/FP16 embedding
  gathers with duplicate, first, and last vocabulary-row IDs.
- A separate `embedding_is_cold_and_excluded_from_gpu_registration` diagnostic
  load failed before the census: at 0.3 GiB top-unused, `mlock` locked
  15,943,712,768 of 16,059,351,040 B and correctly rejected the remaining
  115,638,272 B. This was an environment-limited fixture run, not a placement
  assertion failure. The full force-loaded model test immediately before it had
  passed; the fail-closed lock result is preserved in
  `evidence/t4/embedding-placement.log`.

Validation: targeted Metal unit tests passed; `cargo test -p kaplumba-engine
--test weight_residency --no-run` passed; the checkpoint header census passed;
the full model integration passed (1/1, 8.05 s). Existing compiler warnings
remain. No user kernel/server/CLI changes were modified.

## 2026-10-22 — T5 bounded checkpoint verification reads

Decision: retain full BLAKE3 verification, deterministic probes, metadata
identity/race checks, and the 8 MiB bounded streaming buffer. On macOS,
`hash_file` now requests `F_NOCACHE` on its read descriptor, matching the
existing `ShardReader::open` policy. The cache-hit path is unchanged: it checks
the manifest digest and file identities and hashes no payload bytes. `F_NOCACHE`
is advisory; failure does not skip hashing or weaken validation.

Measured A/B/A/B against hard links to the installed checkpoint (20,074,492,107
payload bytes hashed), with no global cache clearing. An ephemeral Rust example
is archived at `evidence/t5/verify_probe.rs`; it invokes the real public verifier
and reports phase, bytes hashed and wall time. Each full-hash trial had a fresh
isolated `KAPLUMBA_HOME` cache, so all four exercised the FullHash path. Results:

- Normal buffered reads: 14.249 s and 15.314 s (median 14.782 s, 1.065 s spread).
- `F_NOCACHE`: 10.151 s and 9.803 s (median 9.977 s, 0.348 s spread), 32.5%
  lower median full-hash time. Both cache-hit controls hashed zero bytes and
  completed in 10–11 ms.
- Across the corresponding paired captures, host file-backed pages peaked at
  15.66–15.75 GiB for normal reads and 15.34–15.37 GiB with `F_NOCACHE` (about
  0.35 GiB lower). Pressure remained level 1, swap-used did not change, and
  swap-out pages did not increase. Compressor peaks were approximately 2.27–2.30
  GiB. The same checkpoint pages were already warm from prior activity; these
  are warm-cache results, not a cold-cache claim.

The 2026-10-22 T3c run separately reported an identity-cache hit in 0.01 s,
before model mapping. Full verification can add roughly 10–15 s when its
identity cache is absent, but the actual T3c load was dominated by 10.392 s of
weight mapping/copy/pinning. This change improves the verified cold-path read
without altering the full-hash contract; it does not explain or eliminate the
later hot-weight pressure.

Expanded inline tests for truncated payload and unreadable payload failures.
Existing tests cover cache miss/hit, malformed cache, cache write failure,
inode replacement, same-size edits with restored mtime, added/removed/symlinked
entries, canonical-root isolation, in-hash mutation races, sidecar mismatch,
schema/totals errors, and payload corruption. Sabotaged the real
`observed_files != manifest.destination_files` gate: the changed-payload test
then failed because verification accepted the corrupted payload; restored the
gate and reran the suite. Exact failure is archived at
`evidence/t5/payload-check-mutation.log`.

Validation: `cargo test -q -p kaplumba-engine --lib repack_manifest::tests --
--test-threads=1` — 17 passed. `git diff --check` passed. Temporary linked
checkpoint directories, isolated caches and benchmark harness source under
`crates/engine/examples` were removed after capture; only the minimal harness
source and raw OS samples/logs remain under `evidence/t5/`.

## T6 — Share raw scratch with online-attention pass state

Lifetime review: `raw` receives Q/K/V projection results before attention,
then online-attention pass state is read/written during attention, then
post-attention and MLP linear work reuses `raw`. These dispatches are ordered on
the tracked forward queue. No earlier QKV read remains live after the state
write, and no later raw write begins before attention consumes the state. The
alias is therefore valid for the existing command order. Diagnostic output
buffers and the multi-pass state remain distinct when raw is too small; the
state falls back to its own tracked buffer. The fixed-size scratch rule remains
unchanged.

`ForwardScratch::new` now checks raw shape multiplication before allocation,
aliases `attn_pass_state` when its element count fits in raw, and accounts
unique Metal resource identities once. Inline tests cover exact-fit aliasing,
one-float overflow fallback, zero/overflow dimensions and unique census bytes.
The deliberate `<` versus `<=` boundary mutation failed at the expected
resource-identity assertion (`evidence/t6/alias-boundary-mutation.log`), then
was reverted. The updated scratch accounting tests passed 6/6.

The attention pass-bit test writes raw before and after the pass chain, compares
every output bit to the one-dispatch reference, and checks a canary tail. The
whole integration file passed 18/18 in release. This confirms no arithmetic
change at the attention kernel boundary. Source is in
`crates/engine/tests/attention_prefill_pass_bit_exact.rs`.

The forced checkpoint run used `scripts/gpuq try`; at start it reported 0.1 GiB
unused and 1861 MiB existing swap. The model loaded and `warmup_decode` plus
reset completed. It locked 16,001,531,904 of 16,059,351,040 requested bytes;
57,819,136 bytes remained evictable (`errno=35`). A temporary capture test
reported production scratch at 7,508,776 B and verified the same value after
warmup/reset. The prior separate state allocation for 1024 rows was
67,371,008 B (`1024*32*514*4`), all removed because production raw capacity is
larger; this is an exact 64.25 MiB scratch reduction, not an OS footprint
measurement. The temporary test was removed; its source and run record are in
`evidence/t6/`. T6 does not claim that the machine's overall memory-pressure or
20k-context acceptance is resolved.

Validation commands:

```text
cargo test -q -p kaplumba-engine --lib forward_scratch_accounting_tests -- --test-threads=1
cargo test --release -q -p kaplumba-engine --test attention_prefill_pass_bit_exact -- --test-threads=1
KAPLUMBA_TEST_MODEL="$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020" scripts/gpuq try -- cargo test --release -p kaplumba-engine --test weight_residency model_census_matches_the_gxma4_checkpoint_and_allocation_report -- --ignored --exact --test-threads=1
```

## T7 — Reuse the dead gate allocation for gated GELU

The `gated_gelu` Metal kernel has one thread per element. Each thread reads
`gate[i]` and `up[i]`, computes the same tanh GELU and multiply as before, then
writes only `output[i]`; no thread reads another index. Therefore `output ==
gate` is safe with unchanged arithmetic. `ForwardScratch::activated` now clones
the gate buffer, so unique-buffer accounting removes one fp16 allocation.
After activation, the down projection consumes that aliased buffer while gate
and up are dead. The fused gate/up/decode route already writes activated output
directly and remains numerically unchanged.

The stage-tap API publishes both raw gate and activated values. When taps are
requested, `forward_chunk_pick` allocates one temporary activation destination
and passes it through the layer, preserving both diagnostic values and their
existing order. Ordinary inference uses the alias; the diagnostic allocation
is absent from the normal path. The vector-based stage trace continues using
its prior separate outputs. Distinct transform buffers are not aliased.

Added an in-place/out-of-place Metal comparison for widths 1, 63, 64, 65, 1023,
1024 and 1025. It compares all output bits and checks four trailing canary
elements for both outputs. The deliberate wrong-source mutation changed the
kernel to read `output[i]` instead of `gate[i]`; the first width failed with
actual 11258 versus reference 12457. The mutation was reverted, then all six
`elements_metal` integration tests passed, including the new boundary test.
The six scratch-accounting tests also passed; their shape-derived unique
resource total now reflects one fp16 buffer for gate/activated.

For the installed Gxma 4-bit shape (intermediate width 21,504), the eliminated
allocation is exactly `rows * 21,504 * 2`: 43,008 B at decode's one row and
44,040,192 B (42 MiB) at the fixed 1024-row prefill chunk. This is an allocation
reduction, not an asserted throughput gain. No kernel dispatch or arithmetic
was removed, so speed remains to be measured in T10–T18. A forced Gxma test
loaded the real checkpoint, ran both a two-token prefill and a one-token decode
through the tapped separate-output path, reset caches, then reran the same
inputs through ordinary in-place inference. Both capped-logit vectors matched
bit-for-bit; tapped activation also matched the reference element kernel for
the captured raw gate/up values. Raw test source and run details are in
`evidence/t7/`. The test harness's extra warmup call initially failed because
the diagnostic forward had advanced cache positions; removing that redundant
call produced the successful exactness run.

Validation:

```text
cargo test -q -p kaplumba-engine --lib forward_scratch_accounting_tests -- --test-threads=1
cargo test -q -p kaplumba-engine --test elements_metal -- --test-threads=1
KAPLUMBA_TEST_MODEL="$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020" scripts/gpuq try -- cargo test --release -p kaplumba-engine --test t7_stage_tap_capture -- --nocapture --test-threads=1
```

The borrow checker initially rejected holding a reference into `self.scratch`
across the layer loop's mutable spin-scratch setup. The selected output is now
a cloned `Buffer` handle, preserving Metal resource identity without borrowing
`self` for the loop's duration.

## T8 — KV transition and lifecycle decision

No production transition bug or avoidable generation overlap reproduced, so no
pool, allocator or cache-replacement behavior was added. Full-cache growth
allocates a new generation, copies the live prefix, initializes sentinel tails,
and swaps only after the copy. Sliding growth validates and migrates only the
live window, and commits the replacement only after every position matches.
`TextModel` drains the queue before growth/reset; reset replaces caches one
layer at a time. The admission simulator follows those layer boundaries and
charges both generations at each replacement rather than assuming a whole
model-wide duplicate cache.

Added a device-buffer full-cache test using a 2-element stream through 20,000
positions, crossing 1023/1024/1025 and every growth rung. It validates every
key, value and absolute position after migration, then resets to baseline and
checks empty sentinels. Added a sliding migration failure test which corrupts a
live slot and verifies the old capacity, position cursor and full K/V/position
contents survive unchanged. Existing tests exercise queue drainage before
replacement, repeated reset, sliding window/chunk edges and physical wrap.

The full Gxma admission evidence gives 2,478,265,600 B steady KV at 20k and a
2,627,531,152 B modeled load transition peak (149,265,552 B / 142.3 MiB extra).
This is the necessary simultaneous old/new storage while a live cache is
migrated, not evidence of a leak. EOS, output callback failure and cancellation
do not themselves invoke KV replacement; buffers remain owned by the model
until its explicit reset/unload. The model-free lifecycle tests prove that the
reset transition drops grown storage back to baseline. A sustained 20k model
run remains T9 acceptance work.

Mutation evidence: shortening the full-cache K/V prefix copy failed at position
511 with an all-zero key; publishing the sliding target capacity before
validating the live positions failed rollback (`capacity 7`, expected `4`).
Both mutations were reverted, and all 12 `gpu_cache` unit tests passed. The two
admission transition tests also passed. Logs and exact test source changes are
in `evidence/t8/transition-audit.txt` and the two mutation logs.

```text
cargo test -q -p kaplumba-engine --lib gpu_cache::tests -- --test-threads=1
cargo test -q -p kaplumba-engine --lib admission::tests::load_transition_simulates_growth_order_and_reset_overlap -- --test-threads=1
cargo test -q -p kaplumba-engine --lib admission::tests::cache_transition_peak_charges_both_buffer_generations -- --test-threads=1
```

## T9 — Forced 20k memory fit verdict

Ran the five-context forced matrix against the current retained candidate and
the frozen pre-T6/T7 baseline with normal desktop applications open. Both runs
completed the 1k/2k/8k/16k/20k prefill + final-token decode sequence, reset at
each boundary, then unloaded/reloaded, warmed and reset. They were serialized
through `scripts/gpuq try --`. The first attempted frozen build was accidentally
compiled from the main checkout; it was discarded. The baseline target was
cleaned, rebuilt from worktree commit `fe2677a5cf10541928d706d7784836e11b209596`,
and binary identity differs from candidate. Raw traces and test source are in
`evidence/t9/`; exact measured status is in `evidence/t9/summary.md`.

Both runs warned `safe_context=0` and force-continued. At first load, candidate
locked 16,001,531,904 of 16,059,351,040 selected bytes (57,819,136 B failed,
errno 35); baseline locked all selected bytes. Both reloads locked all selected
bytes. System swap-outs increased 18,048 pages (73,924,608 B) during candidate
sampling and 24,736 pages (101,318,656 B) during frozen-baseline sampling.
Global free-memory pressure reached 6%; compressor pages peaked above 160k.
The full matrix completed, but both are AC1 failures, and the candidate first
load is an AC2 failure.

At 20k, candidate allocation was 19,147,729,668 B with 364,990,232 B fixed
scratch; frozen allocation was 19,259,140,868 B with 476,401,432 B scratch.
The 111,411,200 B reduction is the retained T6/T7 aliasing and is not a fit or
speed pass. Candidate/frozen prefill times (ms) were 11,607/11,606 (1k),
24,442/24,475 (2k), 108,406/108,504 (8k), 237,543/237,776 (16k), and
302,162/302,414 (20k). Non-interleaved single observations under differing
host states do not establish a speed gain.

`/usr/bin/time -l` reported 3.49/3.55 GB peak footprint while max RSS was
about 17 GB and model allocation was about 19 GB. This does not reconcile with
the 16.06 GB hot-lock census; do not use these peak-footprint values as valid
process phys-footprint measurements. The independent host swap/pressure samples
still establish AC1 failure. T10 performance diagnostics must remain labeled
pressure-limited until a valid memory-fit run is achieved.

```text
CARGO_TARGET_DIR=/private/tmp/kaplumba-target-baseline cargo clean
CARGO_TARGET_DIR=/private/tmp/kaplumba-target-baseline cargo test --release -p kaplumba-engine --test t9_memory_matrix --no-run
KAPLUMBA_TEST_MODEL="$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020" scripts/gpuq try -- /usr/bin/time -l <t9-matrix-binary> --ignored --exact memory_matrix --nocapture --test-threads=1
```

## T10 — Default chat decode attribution

Added `KAPLUMBA_DECODE_TIMELINE=1` to `ChatSession::turn_controlled` and the
shared `MetalEncoder` without changing the default pipeline predicate,
submission gate, or any arithmetic. The observer reads GPU timestamps only
after existing natural waits and counts encode, submissions, outputs, waits,
dispatches and buffer caps independently. A/B/A check (ordinary desktop open,
32 generated tokens, seed 42) had identical streamed output; TTFT was
503/506/504 ms and decode was 14.05/14.08/14.07 tok/s. These are an observer
check, not a gain; T9's pressure/swap acceptance failed, so they remain
pressure-limited.

Corrected route-label classification: CLI sets `KAPLUMBA_K4_32X64_4SG` as the
normal chat default. It is not an experimental route override. The timeline
reported `pipelined`, `route_perturbed=false`, 31 submissions for 32 emitted
tokens, 163 buffers, 58,559 dispatches, 172.430 ms host encode, 2,097.883 ms
existing waits, and a 2,271.678 ms GPU span. A separate actual GEMV trace found
`linear_gemv_ishizuki_k<unknown>` and
`linear_gemv_ishizuki_k4_colmajor_w2_exact_bench`. The separate per-kernel
profiler showed largest decode shares in down/up/gate projections and output
projection, but its synchronous profiling boundaries invalidate wall rate.
Raw logs, host samples, model/binary identity and commands are under
`evidence/t10/summary.md`.

Coverage was mutation-tested. Removing the default-tile exemption failed the
route classifier assertion; adding the timeline flag to the pipeline selector
failed the chat source/route assertion with a diagnostic. Both changes were
restored and normal tests passed. The Metal encoder unit test also confirms
timestamp reads do not submit or wait. `cargo fmt`, decode-profile unit tests,
the deferred encoder Metal test, full `multi_turn_chat`, TTFT probe tests,
staged-row host-operation test, and release CLI build passed. Existing compiler
warnings remain unrelated.

User scope update, 2026-10-22: host memory reports are warnings/evidence and
must never gate interactive chat load attempts. CLI chat already uses the force
path; server worker still uses `load_from_dir` and can refuse at admission. This
discrepancy is isolated as T10b, with product changes deferred until T10's
commit. Server force behavior must keep partial-lock and OS errors visible.
T10 implementation/evidence commit: `549a4ae7`.

## T10b — Force server chat past OS admission estimates

`KaplumbaModelOwner::load` in `crates/server/src/worker.rs` used the normal
non-forced loader while CLI chat passed `force_load=true`. The server now uses
the forced loader. `crates/engine/src/admission.rs` adds
`admission_check_for_load(force, plan)`, used by `model.rs`, so forced requests
log but bypass an insufficient estimate and normal requests still fail before
mapping. Actual loader errors continue to propagate. Existing
`host_counter_failures_only_become_advisory_for_forced_load` confirms missing
or malformed OS counters warn only for forced requests.

`cargo test -p kaplumba-engine --lib admission::tests` and
`cargo test -p kaplumba-server --lib` passed (36 server tests). The new
insufficient-estimate test failed after mutating the helper to always check the
plan. The server-path test failed after changing the force argument to `false`.
Both mutations were restored; pass and fail logs are in `evidence/t10b/`.
No model/GPU load was part of this task. Implementation commit: `a0456a30`.

## T11 — Chat prefill submission

Added an interactive-chat prefill entry point that reports the encoder's
actual buffer count, dispatch count, and effective cap to the existing opt-in
timeline. The one-shot forward method retains its prior return type and
behavior. A temporary production cap override was used to compare cap 25/50/
100/200/500 for short prompts and cap 50/100/50 at 7,214-token history. The
cap-100 observations did not beat A/A spread, so the production override was
removed before completion; ordinary chat uses the established 50-dispatch
default. The internal cap parameter remains private for the checkpoint-backed
exact-logit test.

The ignored full-checkpoint test compared all materialized FP16 logits for
cap 50/100/50 and passed exactly. It was run via GPUQ after status showed
0.9 GiB top-unused and 3,238 MiB swap; all 16,059,351,040 eligible hot bytes
locked. This proves the cap comparison did not change logits for the tested
prompt. It does not qualify memory fit or speed. Measurements, exact command,
raw logs, limitations, and observed mutation failure diagnostics are in
`evidence/t11/summary.md`. Route mutation failed with the expected compile
type mismatch; cap setter mutation failed the reachability assertion. Ordinary
test verification passed. No performance candidate is retained.

## T12 — Deferred decode submission

Temporarily added `KAPLUMBA_DEFERRED_SPARSE_DISPATCHES_PER_BUFFER` (bounded
1–500, default 500) only to the sparse deferred decode step, then removed it
after A/B/A showed no robust gain. Current interactive code continues to set
500 for deferred buffers. The private per-call cap parameter remains so the
checkpoint-backed test can compare the exact route without runtime state.

The ignored full-checkpoint test compared every materialized logit for five
decode steps at caps 500/250/500; all bits matched. The interactive seeded
sampled replies also matched on both the 24-token prompt and 7,213-token
history. Short rates were 13.85/14.04/14.02 tok/s; long first-turn rates were
12.78/12.90/12.82 tok/s and the 19-token follow-up rates 12.39/12.40/12.38
tok/s. One candidate observation was insufficient given known run variation
and the failed T9 memory gate. Cap 250 increased buffer count from 163 to 283
on short turns, 159 to 279 on long first turns, and 91 to 143 on the long
follow-up. Therefore no default change was retained. Complete data, commands,
output and memory caveats are in `evidence/t12/summary.md`. The temporary
candidate binary was rebuilt away before its hash was captured; timeline output
confirms each cap, but the original executable hash is an explicit evidence
limitation.

Five deferred Metal lifecycle tests passed. Mutation moved submission before
the staging check; the existing status assertion failed because a rolled
buffer was no longer `NotEnqueued`. Cap-selection mutation and production
wrapper mutation each failed the focused source-path assertion. A new source
contract check covers cancellation waits and output-error cache reset; removing
the cancellation wait made that assertion fail. Existing compiler warnings
remain unrelated.

## T13 — K4 short-query SIMD-row candidate rejected (2026-10-22)

The existing dirty `KAPLUMBA_K4_SIMD_ROWS` experiment had shown a 6.31%
shape-weighted synthetic Q15 gain, but the required real-checkpoint gate failed.
An ignored engine integration test forced the current K4 32x64/4SG route in
baseline/candidate/baseline prefill order on the verified checkpoint and
compared every FP16 vocabulary logit. The candidate differed at 176,844 of
262,144 logits; baseline A/A differed at zero. First differences included
small one-or-two-half-ULP changes. The run passed through `scripts/gpuq try --`
after `gpuq status`; all required hot-weight bytes were locked. Raw failure:
`evidence/t13/full-model-simd-ab.log`; pre-run queue/pressure/swap state:
`evidence/t13/full-model-simd-ab.status`.

Before the full-model gate, the isolated candidate probes had passed synthetic
raw-FP32/final-FP16 equality over all eight checkpoint projection shapes and
Q=1, 7, 14–17, 24, 31–33, 63–65, with prefixed/suffixed weight guards and
output canaries. Mutation checks for SIMD input lane, row stride, sign index,
finalizer lane and selector reachability failed as expected. This demonstrates
why synthetic equality is not enough: a real model activation path exposed
rounding differences missed by the probe. The failing candidate was not timed
further.

Removed only the SIMD-row implementation, pipelines, dispatch selector, and
candidate tests from the working tree. The full exact dirty patch is retained
as `evidence/t13/rejected-k4-simd-candidate.patch` so the experiment remains
reviewable/recoverable. Existing K4 32x64 route was left intact; its focused
synthetic tail/exactness test passed:

```sh
scripts/gpuq try -- cargo test -p kaplumba-kernels --test tile_mma_variants \
  k4_32x64_four_group_tile_preserves_bits_on_query_and_projection_tails \
  -- --exact --nocapture --test-threads=1
```

I initially mistyped a different ignored test name and ran its old T5g34 Q14/Q16
synthetic benchmark. Its output was noisy (cache transitions and high A/A
spread), so it is explicitly excluded from T13 and no speed conclusion is
drawn from it. The existing 32x64 route still needs a real-checkpoint
logit/same-seed comparison before any new default claim. T13's negative
qualification decision is recorded in the following commit.

## T14 — Existing exact fused-QKV route (2026-10-22)

Added ignored test harness `crates/engine/tests/k4_fused_qkv_full_model.rs`.
Each process loads one model instance and records prompt/decode FP16 logit bits
to JSON; a separate no-model comparator checks exact equality, row lengths,
greedy IDs, and baseline/candidate selector metadata. Set
`KAPLUMBA_FORCE_LOAD=1`, `KAPLUMBA_K4_COLMAJOR_W2_EXACT=1`, and
`KAPLUMBA_K4_TRANSFORM_REUSE=1` in both arms, with
`KAPLUMBA_K4_FUSED_QKV_EXPERIMENT=1` only in the candidate. Using the same
transform-reuse setting isolates the fused QKV/finalizer grouping.

On the verified checkpoint and `Hey` prompt (14 token IDs), prefill logits and
each of nine full decode-logit rows (262,144 FP16 values per row) were exactly
equal. All ten generated greedy IDs matched. `KAPLUMBA_TRACE_GEMV=1` printed
`linear_gemv_ishizuki_k4_fused_qkv_exact`, proving this run reached the
candidate. Evidence: `evidence/t14/baseline-transform-reuse.json`,
`fused-traced.json`, and `fused-trace.log`. A separate CLI run with seed 7129,
temperature 0.7 and 32 generated tokens produced identical response text in
both arms (`sample-baseline.log`, `sample-fused.log`).

The JSON comparator passed on clean data. I changed the first candidate
prefill-logit bit in a temporary JSON; it failed with `prefill logits differ`.
The temporary file was removed and the clean comparator passed again. Existing
`cargo test -p kaplumba-engine --lib model::qkv_sign_tests -- --nocapture`
passed 5/5. Those guard tests cover exact checkpoint descriptors, V presence,
input widths, transform readiness, precomputed norms and shared-sign
eligibility. The old F11b disabled-flag mutation also failed at the guard
assertion (recorded in `spec/4bpw-decode-15_8/implementation_notes.md`).

Release binary SHA-256:
`658b4a8f02e8f3aeb21393a03b4b0f86cac2aa83fdd4a0fcbfb5e677ab336ed2`.
With a 23-token prompt and same 16,384 context ceiling, three interleaved
forced CLI A/B/A pairs all produced the same 127-token greedy response and EOS.
Decode rates: A 13.543/13.567/13.563, B 13.732/13.676/13.697 tok/s. Medians
13.563/13.697 (+0.99%); A range 0.18%. Pair gains +1.40/+0.80/+0.99%. Prefill
medians 16.226/16.239 tok/s (+0.08%); TTFT medians 1418.590/1416.764 ms
(−0.13%). All readings and output text are in `evidence/t14/speed-*.log`.
This is below the 5% candidate threshold, therefore preserve the route as
opt-in and make no default change.

Every model load used `scripts/gpuq try --` after `scripts/gpuq status`; the
engine force override intentionally proceeded with `safe_context=0`. Status
snapshots showed around 0.6–1.0 GiB top-unused and 3.19–3.20 GiB swap. No swap
increase was visible across the recorded snapshots, but process-level swap was
not measured. These forced low-headroom timings are diagnostics only. The
release build passed. Focused exactness and speed evidence, invocation and
limits are summarized in `evidence/t14/summary.md`. Implementation commit:
`4a32ad89`.

## T15 — Existing K4 64x64 Direct-A long-prefill screen (2026-10-23)

Amended the plan before implementation to test one existing mechanism only:
K4 64x64/8SG Direct-A (variant 12) against the current 32x64/4SG route (variant
7). The claim is removal of activation threadgroup staging/copy work without
altering weight decode or MMA order. No shader/dispatcher/default changed.
Added ignored release harness `crates/engine/tests/k4_direct_a_long_prefill.rs`.
It forces the route through the public `force_gemm_mma_variant` hook, asserts
`last_gemm_mma_variant`, runs `TextModel::forward_buffer_into_vec`, saves exact
FP16 sampler-input logits and token IDs, and measures only the model forward.

Each A/B/A sample used a fresh release test process, the verified 4-bit model,
the same tokenizer fixture (repeated “The sky appears blue…” sentence), empty
cache, a 20k context ceiling, and force load. Query lengths were 1,024, 2,048,
8,192, 16,000, and 19,872. The last length reserves 128 tokens inside the
20,000 total-token boundary. All model runs used `scripts/gpuq try --` after
`scripts/gpuq status`, one process at a time. Full logits matched exactly and
route IDs were 7/12 at every length. The release comparator passed at each
length; corrupting the candidate evidence's dispatch ID to 7 failed with
`left: Number(7), right: 12`. The existing focused kernel test
`k4_64x64_direct_a_preserves_bits_on_query_and_projection_tails` passed on all
eight projection shapes. Earlier T5g13 Direct-A row-stride sabotage failed its
raw bit check before restoration (see `4bpw-long-context-ttft` notes).

Median-of-A times and exact per-run throughput, derived from the saved
`elapsed_ms` values:

| Query | A median (ms) | B (ms) | A/B/A tok/s | Throughput gain | A/A drift |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 14,479.11 | 13,039.36 | 70.69/78.53/70.76 | +11.04% | −0.10% |
| 2,048 | 30,147.84 | 27,304.48 | 67.92/75.01/67.95 | +10.41% | −0.05% |
| 8,192 | 131,058.72 | 119,615.63 | 62.57/68.49/62.44 | +9.57% | +0.20% |
| 16,000 | 275,200.83 | 252,858.68 | 58.13/63.28/58.15 | +8.84% | −0.05% |
| 19,872 | 354,217.35 | 326,473.98 | 56.12/60.87/56.08 | +8.50% | +0.06% |

Near-20k B warned `mlock` could not lock 57,819,136 B (errno 35), leaving that
share of hot weights evictable. The preceding and following A arms locked all
16,059,351,040 B. GPUQ snapshots during the long series ranged about 3.1–4.0
GiB system swap. This is an intermittent candidate load that violates the
hot-lock requirement and makes near-20k B a forced diagnostic, regardless of
the exact arithmetic and measured rate. Do not expose a product selector or
claim a 20k fit/TTFT benefit until full locks and interactive-chat qualification
hold reliably. Shorter runs had no captured per-process swap counter.

The candidate exceeds the 5% throughput threshold at all tested lengths and
baseline A/A drift is below 0.20%, so the mechanism is worth retaining as an
existing test-only research path. This completes T15's mechanism decision, not
the memory acceptance gate. Raw records, commands, precise invocation and
failure evidence are in `evidence/t15/summary.md` and `evidence/t15/`. Release
test executable SHA-256 is
`0a620d2a0291215c3319796877b2d6983b1ffd08e9ad32d61bd0b49b63f405c4`.
Implementation commit: `b4037f75`.
# T16 long-history attention profile

- Added `crates/engine/tests/k4_long_history_attention_profile.rs`; it force-loads the installed Gxma 4-bit checkpoint, prefills 19,872 tokens, clears the process profile accumulator, and runs one token at position 19,872 with `KAPLUMBA_DECODE_PROFILE=kernel`, warmup 0.
- `DecoderLayer::run_attention` now stamps the diagnostic label `full_attention` or `sliding_attention` from `LayerConfig.full_attention`. This changes attribution text only; dispatches, math, and selectors are untouched. The Gxma config has full layers 5, 11, …, 59 (10 layers) and 50 sliding layers with a 1,024-token window.
- Clean forced release run passed: one profile step, 88.665 ms stamped own time; full attention 8.572 ms / 9.67%; sliding attention 6.515 ms / 7.35%; combined 15.087 ms / 17.02%. Kernel-profile span was 217.726 ms and is instrumentation-distorted, not a decode rate. Both paths merit exactness-preserving mechanism research; no shader candidate or throughput claim yet.
- All eligible weight pages pinned on clean run: 16,059,351,040/16,059,351,040 bytes. The admission gate reported `safe_context=0`; explicit force load completed as requested. The earlier unreset profile recorded two steps and 10.04% combined attention share; not used for the result.
- Command and complete output: `evidence/t16/profile.log`; extracted results and limitations: `evidence/t16/summary.md`. Run uses `scripts/gpuq try --`; do not launch another model concurrently.
- Candidate screen: `crates/engine/tests/attention_decode_flash_matches_split.rs` allows 5e-3 FP16 error because MMA changes summation order, so it cannot meet bit-identical logits. `spec/decode-18tps-sustained/implementation_notes.md` reports the query-head single-pass path is 8.2x slower than split-combine at 1,024 keys and fewer split-KV workgroups were slower at long history. No exact, supported attention mechanism is available to implement without new evidence; preserve the current route.
- T16 implementation/evidence commit: `dc162095`.

# T17 exact decode candidate audit

- T16's clean profile puts 43.545 ms (49.1% of stamped own time) in down/up/gate; q/o use another 14.102 ms. This is an attribution budget, not a stopwatch.
- Existing exactness/speed screens close the current K4 candidates: SIMD rows changed 176,844 full-model logits (T13); fused QKV was bit-exact but +0.99% decode (T14); PV pipeline was +1.0% within A/B/A spread; Direct-A affects prefill and left 57,819,136 B unlocked at 19,872 tokens (T15).
- No new mechanism with bit-identical logits, locked hot weights, and a plausible >5% application decode gain was identified. No kernel source or production route changed. See `evidence/t17/summary.md`.
- T17 implementation/evidence commit: `c56917a3`.

# T18a integration scope freeze

- Reviewed all T10–T17 outcomes. T14 (+0.99% decode), T15 (+8.50% 19,872-token prefill but 57,819,136 B unlocked), T16 (no bit-exact attention candidate), and T17 (no remaining exact decode mechanism) do not meet promotion gates.
- No production route/default is promoted. Existing opt-in/test-only routes remain as-is; T16's two attention names are diagnostic labels only. No shader arithmetic or product selector change is included in final integration.
- T18a implementation commit: `39c18f9f`.

# T18b final focused regressions

- `cargo test --release -p kaplumba-engine --lib admission::tests:: -- --test-threads=1`: 15 passed, 1 ignored (header-only installed-checkpoint estimate), 0 failed.
- `cargo test --release -p kaplumba-cli --bin kaplumba -- --test-threads=1`: 25 passed.
- `cargo test --release -p kaplumba-server --lib -- --test-threads=1`: 36 passed, including `interactive_server_model_load_forces_past_memory_admission`.
- `cargo test --release -p kaplumba-engine --test k4_long_history_attention_profile --no-run`: compiled. The serialized force-loaded T16 run is preserved in `evidence/t16/profile.log`.
- `ruby spec/4bpw-load-pressure-and-speed/evidence/validate_evidence_test.rb.txt`: clean fixture accepted; six named mutations rejected. `ruby .../validate_evidence.rb.txt .../evidence` reports consistency verified and warns that the root historical trace lacks T3a phase markers and is not T3c acceptance proof.
- T18b validation commit: `06abc67b`.

# T18c final verdict

- No production speed candidate is promoted. AC1 fails from the T9 desktop matrix; 20k requested peak was 293,856,316 B above physical memory before reserve and both candidate/baseline runs produced new swap-outs and 6% pressure. The user-selected force-load policy remains warning-and-continue.
- AC2 is inconsistent across observations: a T9 candidate load left 57,819,136 B unlocked, while its baseline and the later T16 run locked all 16,059,351,040 eligible bytes. AC3 accounting/supply diagnostics are implemented but a reliable Metal-inclusive process peak remains unmeasured. AC4 has no promoted gain; AC5 evidence/commits are complete.
- T18 focused tests are captured under `evidence/t18/`; the serialized T16 run is under `evidence/t16/`. Do not present the T15 8.50% prefill result as a retained product gain; it failed the hot-lock gate.
- This concludes the tasks and documents the unmet product outcome. It is not evidence that the original swap or speed issue is fixed.
- T18c final verdict/evidence commit: `bb17203a`.

## D1 — Research amendment after user stopped implementation (2026-10-23)

### Authorization, cleanup and status

- User: stop coding; create or amend a spec and find a credible route to the
  actual goals. Reused the existing confirmed scope and spec folder; no new
  folder was opened. The implementation goal was already paused and remains so.
- Earlier continuation commits e78180a0, 47da5d0b and 4b83a895 only refined docs.
  The copied, unrun crates/engine/tests/k4_memory_context_matrix.rs was byte-
  compared with the archived T9 harness, then removed. It was never compiled,
  run or committed. No product-source change was made by this amendment.
- Existing dirty CLI, admission, model formatting, tests, shaders, server files,
  long-context spec and unrelated scratch/research files were preserved. No
  model loaded; no GPU benchmark, test coverage or new speed result is claimed.
- Current spec/plan replace the active conclusions; tasks preserve T1–T18
  history but leave new product tasks unchecked. A failed experiment cannot
  close the product goal. Implementation requires a subsequent user request.

### Corrections to prior conclusions

1. **The 293,856,316 B deficit was not a physical-fit measurement.** T9 stderr
   explicitly records requested_context=32768, estimated_peak=26,063,660,092 B,
   reserve=6,227,702,580 B and physical=25,769,803,776 B. admission.rs:213–238
   includes the reserve in estimated_peak: 1 GiB driver/scratch allowance plus
   20% of physical RAM. Subtracting it leaves 19,835,957,512 B, not a model
   demand above RAM. The prior wording '20k peak above physical before reserve'
   is withdrawn. This does not prove fit: process/driver/desktop working sets
   were not all measured independently.
2. **T9 used a 32k allocation ceiling for a 20k token workload.** Its harness
   loads without a separate override. The saved admission lines confirm 32768.
   Full KV capacity at the last step can be recovered exactly:
   (2,704,885,000 - 839,065,600) / (10 x 8,196) = 22,765 slots.
   generate.rs:35–81, model.rs:5146 and model.rs:5336 show the existing process
   override and its propagation to full-cache max_sequence_len. An explicit
   20k ceiling clamps the final capacity to 20,000 and calculates 226,619,400 B
   less steady KV. No new default or smaller conversation is required.
3. **Low free counts are not a pressure-state proof.** This research queried
   kern.memorystatus_vm_pressure_level and received 1. The installed SDK's
   dispatch/source.h:254–256 defines normal=1, warning=2, critical=4. XNU's
   sysctl handler returns converted dispatch flags, not the internal 0/1/2/3
   enum. Therefore earlier commentary calling the current machine severely
   pressured solely from 0.2 GiB top-unused was too strong. A single normal
   observation does not establish pressure during a future model load.
4. **T9 swap bytes have unqualified page-size provenance.** The saved raw
   deltas are 18,048 candidate and 24,736 baseline. Historical summaries
   multiplied these by 4096. The current vm_stat header reports 16384 B pages;
   at that size the conversions would be 295,698,432 and 405,274,624 B.
   The T9 TSV does not preserve a page-size header, so preserve raw deltas and
   do not silently rewrite its history to an unverified unit. XNU increments
   vm_statistics_swapouts by swapped compressed-segment size >> PAGE_SHIFT;
   it is swap traffic, not original uncompressed app-byte volume or a measured
   physical deficit. Future traces must retain their own page-size provenance.
5. **memory_pressure -Q free percentage is not a color/critical level.** T9's
   6% is a sampled free percentage. It cannot independently prove a critical
   notification or Activity Monitor's graph color. Positive raw swap-out
   deltas still show swap activity and fail the no-new-swap target for those
   trials, subject to background attribution.
6. **The 5% speed gate was not the user's requested target.** The confirmed
   goal was best repeatable measured gains. Current R8 therefore accepts a
   smaller gain when application A/A controls and a paired confidence interval
   support it. T14's +0.99% remains unqualified for the broader workload; it
   is not automatically promoted by removing this arbitrary gate.

Primary sources used for these corrections (read-only, 2026-10-23):

- [XNU pressure sysctl conversion](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_memorystatus_notify.c#L1652-L1778).
  This supports distinguishing internal pressure enums from dispatch flags.
- Installed SDK:
  /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include/dispatch/source.h:254.
- [Apple pressure subsystem description](https://github.com/apple-oss-distributions/xnu/blob/main/doc/vm/memorystatus_notify.md).
  Its internal-level table must not be applied directly to the converted sysctl.
- [XNU swap-out accounting](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/vm/vm_compressor_backing_store.c#L1353)
  and [vm_stat source](https://github.com/apple-oss-distributions/system_cmds/blob/main/vm_stat/vm_stat.c).
- [Apple recommended GPU working-set size](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize).
  This is a performance recommendation, not a swap-free guarantee or load gate.

### Primary memory path: two quantified, separate changes

The full layer stream is 4 heads x 512 = 2048 FP16 elements, so each key/value
position plus u32 position marker costs 2048 x 4 + 4 = 8196 B. The 50 sliding
layers each use 16 x 256 = 4096 elements and a 1024-slot physical history,
so their total is 50 x 1024 x (4096 x 4 + 4) = 839,065,600 B. Current shared
history was already implemented and is not credited as a new saving.

| Calculated steady subtotal | Bytes | Difference from T9 |
|---|---:|---:|
| T9: 32k ceiling, 20k workload | 19,147,729,668 | 0 |
| Explicit 20k ceiling | 18,921,110,268 | -226,619,400 |
| Plus Q/gate and attended/up sharing | 18,854,001,404 | -293,728,264 |
| Plus optional exact shared-projection cache | 18,246,001,404 | -901,728,264 |

Each subtotal includes 16,077,854,436 B registered hot/arena backing and current
364,990,232 B scratch before the proposed new aliases. It excludes unaccounted
CPU/driver/OS/desktop demand. Arithmetic is not a new runtime or peak measurement.
The last row requires an unapproved, unproven design and cannot be counted as
achieved or required for the primary path.

For a retained 32k ceiling, a distinct optional growth policy rounds full-cache
capacity to 1024-slot quanta after 8k instead of 1.25x. At 20k this gives 20,480
slots, total KV 2,517,606,400 B and saving 187,278,600 B versus T9. This saving
is an alternative to the explicit 20k-cap saving, not additive. Prefix copies,
old/new peak, growth latency and admission simulation must match. Sliding
logical capacity/order must not change. Sources: gpu_cache.rs:291, :600–696;
model.rs:2398–2445; admission.rs:399–550.

Scratch source audit: ForwardScratch::new currently allocates Q/attended at
max_tokens x q_max and gate/up at max_tokens x intermediate. Gxma's dimensions
are 16384 and 21504. Q is consumed by attention before gate is produced;
attended is consumed by O projection before up is produced. Same-object tracked
buffer reuse can therefore plausibly remove two Q-width allocations, totaling
2 x 1024 x 16384 x 2 = 67,108,864 B. This is a lifetime hypothesis, not tested
alias safety. The independent phase ordering is visible in model.rs:1697–2445,
:3440–3498 and the allocations at :4398–4552.

A critical exception was found: stage_taps copies Q and attended only after
DecoderLayer::forward_buffer completes (model.rs:6776–6818). Naive aliases
would destroy diagnostic values. The future task must preserve these via
separate diagnostic scratch or earlier tap capture without copies on the normal
path. Existing T7 separate activation capture is also retained. This is why a
simple buffer-clone edit is not yet an implemented/qualified fix.

[Apple's memory-footprint guidance](https://developer.apple.com/documentation/metal/reducing-the-memory-footprint-of-metal-apps)
supports reusing backing for nonoverlapping lifetimes. The proposed first step
uses the same existing tracked buffer objects; it does not adopt heap aliasing
with undefined old-resource use or add a retained transient pool.

Startup caveat: these KV and large-prefill scratch savings mostly arise after
prefill begins. They cannot explain away load-only pressure from 16,059,351,040 B
of required hot locks. T21 must diagnose that phase separately. Existing F_NOCACHE
verification, sparse embeddings and small copied arena are not new fixes.
No bound on arbitrary desktop applications can guarantee green pressure.

### Prefill: exploit measured evidence, repair the experiment design

- T15's measured long-prefill Direct-A gains remain the best lead: 11.04%,
  10.41%, 9.57%, 8.84%, 8.50% at 1024/2048/8192/16000/19872 tokens; baseline
  A/A drift at most 0.20%. It compares forced variant 7 with 12, final FP16
  logit vectors. It does not qualify all later decode rows or visible TTFT.
- The candidate's failed 57,819,136 B lock occurred at load, before its GEMM
  variant executed. It invalidates that sample's lock qualification, but is
  not evidence of candidate-caused allocation growth. Source: weights.rs:1265
  and :1325–1549; model.rs:5238 onward loads weights before kernel execution.
- Repeated fresh processes needlessly made B vulnerable to a different host
  lock state. Existing force_gemm_mma_variant supports switching kernels within
  one fully pinned model. Fresh caches, equal capacity preparation and explicit
  resets are still required; OS counters cover the whole session.
- CLI current chat route is 32x64/4SG (main.rs:25), whereas general AUTO may
  fall back to the generic tile (linear.rs:5168–5228). A server result must
  establish its own selected route. Do not call a forced variant-7 baseline
  universally shipped across callers.
- Existing reference/omlx/omlx/patches/qwen35_verify_qmm.py:17–55 explicitly
  warns its alternate numerics can diverge; its tile/dispatch ideas are not an
  exactness proof for EXL3 K4. The durable bonsai quantized.h source was inspected
  for layout context only. No reference code was modified or ported.

### Decode: qualify the actual unused combination

- Current exact K4 W2 is already default (linear.rs:1989–2008). The positive
  historical KAPLUMBA_K4_COLMAJOR_W2_EXACT flag is not a new production gain.
- Transform reuse is still opt-in (model.rs:4107–4115). F2 has exact local
  evidence for correct complete SUH-vector offsets; synthetic/local rates
  do not prove model throughput.
- T14 measured fusion with reuse enabled in both arms. Its 13.563 versus
  13.697 tok/s medians (+0.99%) therefore compare D2/D1. Actual shipped D0,
  D1 reuse only, and D2 reuse+exact fusion still need a three-arm comparison.
- Missing-V full layers are excluded from the fused-QKV predicate
  (model.rs:4070–4093). Keep that fallback; do not generalize by model name.
- Preserve the previously measured negative screens: changed-order attention,
  SIMD rows (176,844 changed model logits), native32/finalizer rewrites,
  neighboring-word exchanges, and activation-word loads. Read
  spec/4bpw-decode-15_8/research/results.md and
  spec/4bpw-hardware-decode-feasibility/implementation_notes.md before new kernels.
- [Apple's occupancy discussion](https://developer.apple.com/documentation/xcode/finding-your-metal-apps-gpu-occupancy)
  explains why launch/layout changes require measured resource evidence; it
  does not predict a token-rate gain. T16 own-time shares are not throughput.

### Optional exact shared-projection representation: mechanism and limits

The user was asked whether this optional design may enter a future spec scope.
No answer yet at drafting time; it is excluded from the primary required path.
The question does not relax exact output or authorize coding.

Local raw-K-to-V copy is explicit at model.rs:2244–2252. Full attention has
4 KV heads of 512 dimensions and proportional RoPE factor 0.25. The FP16 K
and V buffers are not themselves equal: V has unweighted RMSNorm; K has
weighted RMSNorm followed by partially applied RoPE. Aliasing them is wrong.
Primary model confirmation:
[Transformers Gemma4TextAttention](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modular_gemma4.py#L909-L1007),
which reuses the projection before distinct K/V norms and K rotation.

A potentially exact representation stores the original FP16 projection, the
original rotated K lanes and separate FP32 inverse RMS values from the actual
K/V producer kernels. Per head it is 1024 + 256 + 8 = 1288 B versus 2048 B.
Saving at exact 20k: (2048 - 1288) x 4 x 10 x 20000 = 608,000,000 B.
Keeping two factors is conservative: identical logical RMS expressions in
separate compiled producer paths must not be assumed bit-identical.

At read, reconstruct V with the original FP16-rounded multiply and nonrotated
K with the original weighted expression; read rotated K directly, including
both halves (0..63 and 256..319). Preserve the original attention accumulation
order and tiled FP16 rounding. Do not compute from rounded V alone or assume
K=V after normalization. Sources: elements.metal:1080–1120, :1187–1250 and
:1308–1366. Prefill and decode can use different norm reduction PSOs, so the
stored factors must come from each real producer, not a recomputed reduction.

This design has not been implemented, mutation-tested or timed. Compiler
reassociation may prevent bit identity even with the same source expression.
Reconstruction also adds arithmetic; reduced storage is not a demonstrated
bandwidth or decode gain. Reject it if any bit or integrated speed gate fails.
There is no new approximate/quantized fallback. No context-sized decode scratch
or second materialized K/V set is permitted.

### Documentation verification and remaining obligations

- Read existing source, manifest/config, T9/T14/T15/T16 evidence and failed
  experiment records. Browsed the primary Apple/XNU and Transformers sources
  linked above. No new kernel or benchmark code was written for this research.
- Recomputed the table scalars in transient JavaScript. Checked the full KV
  capacity inference (22765), exact 20k and bounded-slack alternatives, alias
  sizes and optional 608 MB mechanism. These are design calculations only.
- Future tasks require actual producer/selector sabotage. A saved JSON route-ID
  mutation proves the reader only and must not be promoted to route coverage.
- The spec remains a researched path, not proof the original load/speed problems
  are fixed. Startup fit, combined alias safety, normal-pressure 20k, production
  Direct-A TTFT and default-relative decode gains remain explicitly pending.

D1 document checks: a transient Ruby validator read the installed config and raw
T9 stdout/stderr, recovered full capacity 22,765, and checked every numeric row
above, all R1–R12/task mappings, local Markdown links, pending implementation
checkboxes, paused/stopped wording, and removal of the unrun copied harness.
It passed. This is document validation, not engine test coverage. The additional
check `git diff --check` passed. No compilation, kernel mutation or model run
was necessary for the documentation deliverable; all future behavior checks
remain pending. The optional KV question remains unanswered and outside the
primary implementation scope. Documentation commit and checklist record follow.

D1 amendment documentation commit: 0921fe75. The checklist now records that
commit; only the documentation/research deliverable is complete. AC1–AC5 and
all future implementation/qualification tasks remain pending. The implementation
goal remains paused.

### PF1 — bounded real Metal allocation screen (2026-10-23)

Source: detached worktree at `8f3d2097`, dedicated target
`/private/tmp/kaplumba-preflight-target-20261023`; only the new ignored probe
was added. No checkpoint loaded and no product policy changed. Exact command:

```sh
CARGO_TARGET_DIR=/private/tmp/kaplumba-preflight-target-20261023 cargo test -p kaplumba-engine --release --test load_speed_memory_preflight --no-run
scripts/gpuq status
scripts/gpuq try -- /private/tmp/kaplumba-preflight-target-20261023/release/deps/load_speed_memory_preflight-410fa59e4ab1c746 --ignored --nocapture --test-threads=1
```

Actual `MTLBuffer.length()` totals for one full cache: P32 at 20k live positions
186,581,940 B (22,765 physical slots); P20 163,920,000 B (20,000 slots).
Ten such layers save 226,619,400 B. Every migrated K/V element and position was
checked on every 1024-row growth; empty tails, rejected 20,001 growth retaining
the owner, and reset to 512 passed. This is one cache measured then multiplied
by ten, not a full-model OS memory measurement.

1024-row Gxma scratch: 364,990,232 → 297,881,368 unique allocated bytes after
Q=gate and attended=up; actual identities remain disjoint between attention
input/output. Saving 67,108,864 B; combined 293,728,264 B = 280.1211 MiB.
Probe calls the actual `decode_partial_elements(32,512)` helper; an initial
16-split stand-in understated unrelated scratch by 3,158,016 B, corrected
before the final run. This says nothing yet about safe buffer lifetimes.

Mutation sensitivity: doubling the actual `ensure_capacity` `new_bytes`
expression in the disposable worktree failed `actual key allocation length`
(10,240,000 vs 5,120,000). Restored it. Aliasing Q to up instead of gate failed
`Q must share gate owner`. Restored, rebuilt and reran successfully (0.60 s).
Logs: `evidence/preflight/pf1/{allocation-mutation,alias-mutation,restored}.txt`.
Verdict: allocation benefit confirmed; pursue the model exactness screen.
These savings arise after context/scratch growth, not initial weight locking.

### PF2 — scratch alias model screen (2026-10-23)

Probe source: `probes/model_preflight.rs`, attached only in the disposable
worktree as a child of model.rs. `evidence/preflight/pf2/worktree-attachment.patch`
records the module attachment and an unrelated existing admission unit-fixture
compile repair (`startup_demand_bytes: 0`); neither changes product execution.
Build: same dedicated target as PF1, `cargo test -p kaplumba-engine --release
--lib model_preflight::alias_screen --no-run`. Baseline binary SHA256 before
mutation fixture refinement:
`630de5a4a82480b244e3dfc33383ecd9fc1b230c8f1a7c7a9fdb3efa830833e9`.
Run through `scripts/gpuq status` / `scripts/gpuq try --`, setting
`KAPLUMBA_TEST_MODEL=$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020`,
`KAPLUMBA_CONTEXT_LIMIT=20000`, `KAPLUMBA_PREFLIGHT_OUT=<absolute report.json>`,
then the generated `kaplumba_engine-436afe351551d1b0` unit binary with
`model::model_preflight::alias_screen --ignored --exact --nocapture --test-threads=1`.

One model per process; baseline → alias → restored baseline, 6- and 1024-token
prompts. Each arm compares the prefill final row plus four decode final rows,
262,144 FP16 logits per row, in process; CPU sampling seed 314159 is repeated.
All compared bits and sampled IDs matched. Ordinary ChatSession seed 314159,
8 output IDs, also matched in both layouts (20-token chat prompt). Scratch
364,990,232 → 297,881,368 B confirmed on the loaded model. No stage taps used;
tap-preservation, long context, cancellation/errors and production fallback
remain unqualified. Correctness passed; execution-time spread was larger than
the observed sub-1% alias difference, so no speed gain is claimed.

Real unsafe alias mutation overlaps MLP gate/up buffers; the actual GPU math
changed 262,119 of 262,144 final logits on row 0, failing the normal equality
assertion with `alias versus baseline`. An earlier Q/attended overlap did NOT
change the tested outputs; retained as `inconclusive-q-attended-overlap.txt`,
not a successful sabotage. The decisive gate/up corruption is under a test-only
environment switch in the fixture, disabled in all normal runs.

Memory caveat: first forced load requested 16,059,351,040 hot page bytes,
locked 15,841,837,056; 217,513,984 evictable (errno 35). Native page size
16,384. Pressure 1 before → 2 after load. Swapouts rose 191,654,151 →
191,677,319 at load (+23,168 pages = 379,584,512 B), then 191,804,903 after
both prompt cases (total +150,752 pages = 2,469,920,768 B). These are system
counters, not process-attributed swap, and the desktop was not closed. Second
restored run: 261,570,560 bytes stayed evictable; no swapout increment during
load, then +26,872 pages (440,270,848 B) during the 1,024-token prompt and
pressure changed 1 → 2. `/usr/bin/time` from the first run reported footprint
1,607,922,216 B even while resident pages reached 15,936,389,120 B: do NOT use
this anomalous result to claim total model backing or a successful memory
budget. Keep both raw fields; mapped/Metal accounting requires the future
phase-specific ledger.

Verdict: alias lifetime approach merits production investigation after this
bounded exactness screen; no full-context or swap-free claim. Restored rerun,
mutation failure, and raw evidence are preserved in the PF2 evidence directory.

### PF3 attempt and speed-candidate assessment (2026-10-23)

A disposable probe `direct_a_chat_screen` compiled successfully in the PF2
worktree, adding alternating A/A/B/A/B/A routes for 256- and 1,024-token
forwards plus actual chat. It loaded the verified checkpoint through GPUQ with
490,127,360 B of eligible hot pages evictable (errno 35; 15,569,223,680 B
locked) and host swap already at 3,193,113,149 B. No forward timing line was
reached after 2 minutes; `sample` showed the test thread waiting for a Metal
command buffer in `MetalEncoder::tick` during `encode_rms_norm`. Terminated the
probe and preserved the sampler under `evidence/preflight/pf3/`. Swap then read
3,462 MiB. This is a failed feasibility attempt, not evidence that Direct-A is
slow or incorrect. PF3 remains unchecked and no route default changed.

Use existing T15 only within its gate: Direct-A (variant 12) had exact logits
and 8.50–11.04% faster isolated forward at 1,024–19,872 tokens, with very small
A/A drift. However the 19,872-token candidate left 57,819,136 B of hot weights
unlocked, and no chat-visible TTFT/production default proof exists. Therefore it
is a strong isolated prefill lead and not currently worth promoting under the
required full-hot-lock/normal-desktop constraint.

T14 decode evidence is bit-exact and its D2 fused+reuse arm measured +0.99% over
D1 reuse-only, with A/A drift around 0.18%; D0 shipped defaults were not in that
comparison. That is too little evidence for a decode default change. No extra
full checkpoint loads were made after the stalled PF3 run. PF4 remains
unchecked; the shipped-default comparison and reliable interval are still
required before any decode implementation claim.
