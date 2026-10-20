# Handover notes: 4 bpw root-cause investigation

## 2026-10-20 — Authorization and research boundary

- User stopped implementation, explicitly confirmed a new investigation spec,
  then requested research as well and specifically asked to revisit the old
  swap/page-corruption work. Current work is documentation and read-only research.
- Previous implementation goal is paused. No engine, kernel, server, checkpoint,
  diagnostic harness, default, or host setting is changed by this work.
- Created this folder in the main workspace for visibility. Main baseline is
  `61dc5b28c74ff16d4257c3e9a15a91e6cfd6b91f`; isolated implementation baseline is
  `2078f440` on `work/4bpw-coherence-memory-pressure-20261020`.
- Main workspace already has edits to server `api.rs`, `assets.rs`, `worker.rs`,
  untracked `scratch/`, and unrelated prefill evidence. Do not stage them.
- No model run, new benchmark, test, or sabotage was executed for this research.
  The earlier debug admission diagnostic was terminated after the pause. Its
  partial scan has no admission or timing result. Do not describe it as header-only.

## Current artifact observations

- `target/release/kaplumba`: 7,516,000 B; mtime
  `2026-10-20T08:08:54+0530`; SHA-256
  `e789c34482e37e637e8dd2b779e0cfd65a92c59a1e66eb2f2c2abedf7ed916c2`.
  Its exact build commit/diff is unknown. Mtime precedes scratch commit
  `a6338bc1` (08:25) and default-ring commit `804f875b` (10:52); do not credit
  source changes to this binary without a reproducible build identity.
- The branch diff includes attention/model/cache changes; `weights.rs` and
  `metal.rs` match between these branch heads. The main branch has bounded
  sliding history default-on for eligible shapes, the isolated branch does not.
- Source config: hidden 5376, intermediate 21504, 60 layers, 32 Q heads;
  50 sliding layers use 16 KV heads x 256 dimensions, window 1024;
  10 full layers use 4 KV heads x 512 dimensions. Positional model limit 262144;
  runtime 4 bpw policy is 16384. Head is 8 bpw, not 4 bpw.
- The verified repack manifest declares 20,074,492,107 B destination files;
  embedding 2,818,572,288 B, head 1,409,821,188 B, layer trellises
  14,643,363,840 B, vision 1,151,487,072 B. Totals `copied`/`transformed`
  overlap those class totals; do not sum both classifications.
- Text/head trellis payload: 411 tensors / 16,052,649,984 B. Declared manifest
  digest is `5dfc4d7c87e4eaea7768c8d48d4750eeadc63c47e8d04dd75b70b12dfa602c61`.
  This research read JSON/sidecar values, not all checkpoint payload; current
  full-file authentication is not re-established.
- A `scripts/gpuq status` observation during research reported no model holder,
  0.8 GiB top-unused, 6.2 GiB system active pages and 2889 MiB existing swap.
  This is a transient host observation, not an inference measurement. It is
  below the mandatory 14 GiB load threshold; no model load was attempted.

## Static findings and source locations

- Full checkpoint hashing before admission: `safetensors.rs:1158-1182`,
  `repack_manifest.rs:130-149,155-202,454-477`, `model.rs:4534-4565`.
  `hash_file` opens files separately from `ShardReader` and has no F_NOCACHE
  setup. A normal manifest inspection reads excluded embedding/vision files too.
  This proves extra I/O/work, not a measured leak or current swap cause.
- CLI calls full loader at `crates/cli/src/main.rs:104-106`; server worker at
  `crates/server/src/worker.rs:441`. Display labels read small config files.
  No repeated full scan in one normal CLI load was established by this audit;
  do not invent a duplicate-inspection cause.
- Default aligned colmajor K4 decode: `linear.rs:1859-1916,2538-2664` falls back
  to the layout-aware EXL3 family. The specialized K4 colmajor implementation
  at `linear_repacked.metal:5270` has `_bench` suffix and cannot match the
  production exact-name lookups. `rate4_colmajor_bit_exact.rs:1-35` documents
  that interlock. This is a route finding, not a measured slowdown magnitude.
- 3 bpw-specific eligibility: cross-layer fusion `model.rs:1427-1440`, MLP
  fused gate/up `:2817-2823`, MRHS `linear.rs:4934-4941`. Availability of a
  fast 3 bpw route does not imply 4 bpw gets it.
- Existing full-model comparator is weaker than full requested coherence:
  `real_4bpw_coherence.rs:60-95` captures last-row layer taps; `:206` skips
  greedy equality below margin 0.25; `:249` writes JSON after assertions.
  It performs one forward per prompt, not 200 generated tokens or actual chat.
- `rate4_8_real_weights_bit_exact.rs:21-23` claims fp16 equality in its header,
  while its current assertions at `:325-370` use normalized error. That
  inconsistency is a claim-audit finding; no new numerical failure is established.

## Prior swap/page-fault fix requested by user

- Relevant spec: `spec/llama-mlock-zero-swap/`. It follows
  `green-memory-residency` and `persistent-green-residency`, whose placement
  policies differ and cannot be combined into one current guarantee.
- `becd9c2f` and `373924e0` are ancestors of both current branches (`git branch
  --contains`). Current source still allocates `target * stream_len * 2` bytes
  per K/V buffer (`gpu_cache.rs:306-318`) and wipes the new position tail with
  `(target-live)*4` bytes (`:363-364`).
- Current trellis copy exclusion is `weights.rs:1065-1074`; explicit
  `KAPLUMBA_RESIDENT_WEIGHTS` can opt into copying. `ShardReader::open` sets
  F_NOCACHE at `:2134-2138` but does not check its return value. Zero-copy
  views round with dynamic page size at `:2203-2225`; `page_size` at `:2286`
  uses sysconf with 16384 fallback. No live MADV_DONTNEED/drop_cache or
  pin_realigned_copy function was found; stale comments mention the removed helper.
- The old spec's crash postmortem cites two 2026-10-09 DiagnosticReports files;
  neither exists at the named path now. Treat its DART/root-cause account as
  historical reporting, not a crash independently reproduced or proven here.
- Its tasks 1–6 are recorded complete, but task 7 (physical footprint, green
  pressure, system swap verification) remains unchecked. The spec's opening
  zero-swap guarantee is not itself completed acceptance evidence, particularly
  for today's larger 4/8 bpw checkpoint.

## Source-derived memory calculation, not a runtime measurement

- Derivation follows `gpu_cache.rs:26-35,600-720` and
  `admission.rs:265-503`: capacity grows by ceil(5/4), full seed 512, sliding
  seed 2, chunk 1024, policy ceiling 32768. Full position cost 8196 B/layer;
  sliding position cost 16388 B/layer. Simulate replacements in layer order
  and include reset overlap. No relevant environment override is assumed.
- Carry forward the logged 16,077,993,060 B weight estimate as an input, not a
  newly measured allocation. Use driver/scratch allowance 1 GiB and physical
  headroom ceil(24 GiB / 5) = 5,153,960,756 B. Do not add actual scratch again
  on top of the allowance in that admission total.
- Admission's 16k full capacity is 18212. With bounded history, sliding capacity 1024,
  KV steady 2,331,721,120 B, transition/reset peak 2,451,128,644 B,
  admission total 24,756,824,284 B = 23.0566 GiB. This leaves only 0.9434 GiB
  for other non-reclaimable use under that formula.
- With legacy sliding capacity 2048, KV steady 3,170,786,720 B and peak
  3,290,194,244 B; admission total 25,595,889,884 B = 23.8380 GiB, leaving
  0.1620 GiB. These predicted totals include reserve; they are not footprints.
- Correction from tracing runtime construction: the above values reconstruct
  **admission's formula**, not the loaded model's true capacity bound.
  `model.rs:4686-4689` clamps `max_sequence_len` to `requested_context`;
  `:1223-1227` clamps the initial cache and `:2048-2052` passes the layer bound
  to `ensure_capacity`. Admission instead uses the 32768 global ceiling at
  `admission.rs:275,381`, including initial/reset accounting. At a 16384 policy,
  runtime full capacity is capped at 16384 rather than 18212. Both branches
  contain the runtime clamp (introduced by `11d2b86b7`). This is a static
  estimator/runtime mismatch; no regression test or production trace was run.
- Recalculating with the runtime context bound at 16k: bounded-history steady
  KV 2,181,898,240 B / replacement peak 2,301,305,764 B; legacy steady KV
  3,020,963,840 B / peak 3,140,371,364 B. Admission overcharge relative to that
  geometry is 149,822,880 B (142.882 MiB). With the same weight/reserve inputs,
  derived totals become 22.9171 GiB (bounded) / 23.6985 GiB (legacy), leaving
  1.0829 / 0.3015 GiB. Neither result is a measured footprint or feasibility proof.
- Static changes documented by `spec/exact-scratch-kv-memory` total
  186,816,000 B scratch + 839,065,600 B sliding allocation = 1,025,881,600 B
  (0.9554 GiB) at saturated legacy sliding capacity. Actual physical saving,
  whole-model quality, and speed remain unmeasured.
- Report and CSV must retain those provenance/uncertainty limits. A tight
  budget is a feasibility warning, not proof that no possible clean host fits.

## Reproduction commands for this read-only research

```bash
git status --short
git diff --stat HEAD work/4bpw-coherence-memory-pressure-20261020 -- crates
git branch --contains 373924e0
git branch --contains becd9c2f
stat -f '%N | %Sm | %z bytes' -t '%Y-%m-%dT%H:%M:%S%z' target/release/kaplumba
shasum -a 256 target/release/kaplumba
jq '(.text_config // .)' ~/.kaplumba/models/Gxma-4-bit-split/config.json
jq '{destination_total_bytes,totals}' ~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020/kaplumba-repack-manifest.json
scripts/gpuq status
```

Memory arithmetic was calculated in transient JavaScript from the cited scalar
recurrences and config fields; no project code or new executable was written.
It has not been checked against a newly executed admission plan at 16k.

## Primary platform references inspected

- [Apple mlock manual](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/mlock.2.html):
  physical locking, process/system limits, and unchanged lock state after a failed
  call. This supports interpreting partial required-lock failure, not a quality
  explanation.
- [Apple requestResidency](https://developer.apple.com/documentation/metal/mtlresidencyset/requestresidency%28%29):
  preparatory work can be deferred under contention. Retrieved Apple's linked
  Markdown using curl because the web fetcher rejected its content type.
- `reference/omlx` exists at `3f2d07e`; model-discovery code recognizes Gemma 4.
  Recognition alone is not an independent EXL3 numerical reference. No code ported.

## D0 document validation

- Checked R1–R7 mapping to the investigation checklist and reviewed cited local
  paths/baseline differences. All investigation tasks remain open.
- Parsed `inventory.json` with jq. Checked all 16 CSV rows for column count,
  `total = weights + KV peak + driver/scratch allowance + headroom`, and
  `remaining = physical total - total`. These are document/data checks, not
  implementation-test coverage or confirmation of runtime allocation behavior.
- `git diff --cached --check` passes. Staged paths are only this new folder;
  pre-existing server edits and untracked scratch/prefill files are excluded.
- No runtime tests were run for these documentation changes.
- D0 specification/research commit: `27362834`; recorded immediately in the
  following documentation ledger commit.

## 2026-10-20 — I2 checkpoint trust and inspection audit

- Added `evidence/inspection-audit.md` from current source. Main order is
  `TextModel::load_from_dir` → `inspect_model_dir` → full repack inventory and
  probes → host admission → device/mapping/weights. The hash scan precedes
  admission and includes destination files not selected for text inference.
- `repack_manifest::hash_file` opens files without `F_NOCACHE`; later
  `ShardReader::open` sets it. This is only a cache-advice difference; no cache,
  paging, or swap measurement was made.
- Authenticated destination file identity covers all non-sidecar regular files;
  selected tensor records and up to eight deterministic probes add descriptor,
  shape/range, and payload checks. Source-file identity and numerical transform
  equivalence are not proved by loading the destination.
- Existing corruption/descriptor unit-test code was inspected, not run. No
  test coverage claim is made. No trust or production code changed.
- I2 is complete as a static audit; it does not prove repeated inspection in one
  normal load or explain physical memory effects.
