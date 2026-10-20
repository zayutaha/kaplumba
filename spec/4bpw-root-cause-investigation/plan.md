# Investigation plan

## Architecture and data flow

```text
artifact + runtime inventory
  |
  +-> file/descriptor inspection -> independent bounded numerical reference
  |                                  -> first failing operation/route
  |                                  -> prompt/sampler/entrypoint isolation
  |
  +-> non-overlapping memory ledger -> physical feasibility calculation
  |                                  -> safe phase-by-phase OS observations
  |
  +-> loader call graph + route census -> safe release performance attribution
                                      -> interleaved causal controls
  |
  v
evidence ledger -> interaction analysis -> report + proposed implementation work
```

Correctness localization starts before 16k production admission is solved.
File-only and bounded CPU work can proceed when a full model cannot fit.
Production run restrictions still apply to all model/GPU loading. Work on the
three tracks can be sequenced by available host state without making one
track's success a prerequisite for another track's safe research.

## Baselines and identity

The inspected worktrees at authoring time are:

| Worktree | Baseline | Role |
|---|---|---|
| Main workspace | `stepwise-clean-3724c01`, `61dc5b28` | Contains later scratch/KV/attention changes and unrelated existing user edits. New spec lives here. |
| `/private/tmp/kaplumba-4bpw-work` | `work/4bpw-coherence-memory-pressure-20261020`, `2078f440` | Paused 4 bpw implementation and its evidence. |

Re-inventory before execution; these are starting identities, not immutable
claims about future state. A branch diff currently includes engine/cache/model
and kernel changes. Do not treat different binaries as the same treatment or
attribute their differences to checkpoint layout alone. Later experiments use
an isolated worktree, an explicit `CARGO_TARGET_DIR`, and a recorded baseline.

Checkpoint roles:

| Checkpoint | Role and trust boundary |
|---|---|
| `~/.kaplumba/models/Gxma-4-bit-split` | Row-major 4/8 bpw source control; correctness must be independently checked. |
| `~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020` | Fresh verified repack candidate; revalidate current identity before using old validation results. |
| `~/.kaplumba/models/Gxma-4-bit-split-repacked` | Historical failing repack; distinct artifact, never silently substituted for the candidate. |
| Existing 3 bpw checkpoint | Optional runtime/semantic control; discover and record its actual path and identity before use. |

## File/module touchpoints

These are investigation entrypoints, not approved production modifications.
Line numbers in the handover notes refer to the explicitly named baseline.

| Files | Current behavior / question | Intended investigation |
|---|---|---|
| `crates/engine/src/bin/repack_model.rs`, `repack_manifest.rs`, `safetensors.rs` | Transform, per-module layout descriptors, manifest trust, complete file hashing and probes | Audit source/destination identity, every payload class, head exception, repeat inspections, and integrity cost; preserve authentication. |
| `crates/engine/src/exl3.rs`, `crates/kernels/src/linear.rs`, `linear.metal` | Scalar decode and layout/rate-specific projection dispatch | Establish independent format fixtures and production route identity, then first incorrect arithmetic/indexing result. |
| `crates/engine/src/model.rs`, `crates/kernels/src/attention.rs`, `attention.metal` | Full forward, diagnostics, attention and synchronization | Trace embedding through layers/logits; split a failing layer into operations; inspect positions, masks, caches, head and completion boundaries. |
| `crates/engine/src/weights.rs`, `admission.rs`, `metal.rs`, `gpu_cache.rs` | Mapping/pinning, physical estimate, allocations, growth/reset | Reconcile unique physical ranges and allocation lifetimes; calculate lower bounds and localize pressure. |
| `crates/engine/src/chat.rs`, `tokenizer.rs`, `sampler.rs`, CLI and server entrypoints | Prompt construction, generation policy and displayed output | Compare exact IDs, role markers, policy/RNG, tokens and decoded text across actual entrypoints. |
| `crates/engine/tests/real_4bpw_coherence.rs`, `rate4_8_real_weights_bit_exact.rs`, `rate4_colmajor_bit_exact.rs` | Existing comparison/projection harnesses | Audit route reachability, assertions, low-margin handling and failure evidence before reuse. |
| `crates/engine/tests/chat_render.rs`, `device_sampler.rs`, `web_sampling.rs` | Partial template and sampler checks | Use only within demonstrated scope; add boundary evidence after execution is authorized. |
| `crates/engine/tests/memory_proof.rs`, `weight_residency.rs`, `scripts/gpuq` | Physical-memory observations and GPU access discipline | Validate metric units/meaning and reconcile process versus system observations. |

## Correctness procedure

1. Freeze a short token-ID input, position sequence and policy. Compare raw
   forward before involving a chat template or sampling.
2. Inspect source/repacked byte relationships and per-module format resolution.
   The head can be row-major while layer trellises are column-major.
3. Establish independent known-value cases for 4/8 bpw integer decode, scale
   application, tensor offsets, and rectangular tile grids. A copied production
   index formula is not an independent reference.
4. Use bounded replay of selected projections/operations on stored inputs. If
   needed after authorization, design a Rust CPU diagnostic that reads one
   tile/projection/layer at a time; explicitly budget its allocations and
   validate its arithmetic. Do not load the production full-model hot set.
5. Compare identical intermediate inputs between reference, source and repacked
   routes. Narrow the first mismatch rather than propagating already-different
   upstream values and blaming later operations.
6. Audit `forward_with_layer_taps`: the existing harness captures the last query
   row after layers, not every operation or sequence position. Expand the
   diagnostic scope only at a demonstrated boundary. Preserve failing records
   before assertions; expose skipped checks and input limits.
7. Test prompt rendering, head/logit transformations and sampling as distinct
   boundaries. Compare all greedy tokens, including low-margin decisions.
   Test actual multi-turn history, not a single string describing earlier turns.
8. When safe, confirm the localized cause in the actual full production route.
   Apply the same input on repeated processes and relevant boundary cases.

For the 4 bpw column-major speed question, a small-buffer Metal comparison may
first measure the current production EXL3 route against the unreachable `_bench`
candidate on a real layer shape. Interleave at least three pairs and compare
outputs as well as latency. This can screen a route candidate without loading
the model, but cannot establish end-to-end speed, paging behavior, or production
quality acceptance.

The user authorized investigation followed by fixes for proven causes on
2026-10-20. Diagnostic harness additions and production changes may proceed
only when tied to a demonstrated failure or measured causal cost. Changes
already covered by `spec/4bpw-coherence-memory-pressure` use its task order and
acceptance gates. A finding outside that scope requires a spec amendment before
editing its code. Model loading remains gated by `gpuq` and normal admission;
implementation authorization does not authorize an unsafe forced load.

## Memory procedure and feasibility calculation

Maintain a byte ledger keyed by backing allocation or unique file-page interval.
Assign an owner, backing class, live phase, capacity, and sharing/alias identity.
Do not add a mapped byte, its locked byte, and its Metal view as three physical
allocations. Separate excluded file bytes from text working-set bytes and
logical KV occupancy from allocated capacity and replacement overlap.
Reconcile the loaded layer's `min(max_position_embeddings, requested_context)`
bound against admission's current policy-ceiling calculation; they differ in
the inspected source. Retain both the current estimate and runtime-derived
prediction until an allocation trace validates the actual behavior.

Audit prior fixes before proposing a new memory change. The starting history
includes `becd9c2f` (exact KV sizing/position wipe) and `373924e0` (zero-copy
trellis, host-page locks, page alignment/direct reads/residency changes) under
`spec/llama-mlock-zero-swap`. Both commits are ancestors of both starting
branches. Inspect their live behavior and environment overrides; ancestry alone
does not exclude a later regression. Earlier green/persistent-residency specs
used different placement policies. Their measurements and guarantees must be
interpreted against those policies, and their missing acceptance cannot be
inherited as proof. The old crash-log paths are absent on this machine now.

Evaluate two views:

- **Required model working set:** unique hot pages plus live anonymous/Metal
  allocations and measured driver requirements, by phase and context.
- **Physical budget:** 24 GiB minus measured unrelated non-reclaimable host use
  and the existing >=20% headroom requirement. Reconcile host use and the older
  reserve estimate so the same cost is not counted twice. Treat cached clean
  pages as reclaimable with an observed cost, not guaranteed free capacity.

The result includes a necessary lower bound, a measured realistic peak, and
uncertainty. A lower bound above the available budget establishes infeasibility
under those constraints; a lower bound below it does not prove a safe run.

For safe runs, correlate monotonic timestamps across OS samples and phase
events. Record integrity reads, model mapping and locking separately. Use
`/usr/bin/time -l` for OS-reported footprint only after checking that the output
is plausible and belongs to the measured process; prior contradictory values
must not enter the budget as trusted numbers. Never use guessed `task_info`
offsets or interpret resident-page counts as total physical footprint.

Five grow/reset cycles and 1k/2k/8k/16k ladders are follow-up measurements only
where safely admitted. Capture swap/pressure before load and through teardown;
report phase attribution limits if the OS data cannot identify the evicted owner
or distinguish model-file from unrelated page-ins.

## Performance procedure

Audit the loader statically first. In the inspected implementation,
`inspect_model_dir -> load_and_verify -> inventory_files -> hash_file` streams
every checkpoint file before the model's memory admission decision. Determine
call counts and bytes read; measure release integrity cost separately from
device setup and inference. Do not bypass those checks for production timing.
Naturally observed first/repeated reads can be compared; an OS cache purge or
unverifiable claim of a cold cache is not part of the protocol.

After safe admission, collect unprofiled end-to-end measurements and separate
profiled attribution runs using the existing GPU profiler. Log actual routes,
query shapes and runtime overrides. Compare short and long contexts, source
and repack, and an unchanged 3 bpw control where useful. Use at least three
interleaved pairs, matched token counts/context, comparable host observations,
median/min/max/MAD, and record thermal/cache limitations. Exclude diagnostic
tap copies and CPU references from production speed claims.

Controlled changes can select existing diagnostic/runtime options only when
safe and traceable. No pin-policy change is promoted without paging and speed
evidence; an evictable or rejected required-hot set is not a valid fast arm.

## Evidence interface and on-disk layout

No product format or API changes are proposed. Later research writes:

```text
spec/4bpw-root-cause-investigation/
  evidence/
    inventory.json
    runs/<run-id>/metadata.json
    runs/<run-id>/events.jsonl
    runs/<run-id>/stdout.txt
    runs/<run-id>/stderr.txt
    runs/<run-id>/os-samples.jsonl
    runs/<run-id>/differences.json
    memory-ledger.csv
    hypotheses.json
  report.md
```

`metadata.json` records R1 identities, command/argv, profile, explicit environment
overrides, integrity status, model/tokenizer/config digests, token IDs, output
budget, policies, host baseline and start/exit status. Never dump arbitrary
environment variables or secrets. Treat user transcripts as private data;
use the fixed synthetic corpus in committed evidence.

Events have a schema version, run ID, monotonic timestamp, phase, operation,
layer/query/decode position, route/shape, units and measured-versus-estimated
origin. Missing observations are explicit nulls with reasons, never zeroes.
Preserve exact selected tensor/logit fixtures as bounded files with digests;
do not duplicate weights or commit multi-gigabyte traces. Paired runs link IDs
and identify the single changed factor. A failed run still publishes its
metadata and the last valid/failing event before returning failure.

`hypotheses.json` records symptom, proposed mechanism, evidence IDs, discriminating
control, counterevidence, confounders and status. `report.md` quotes the decisive
observations and links raw evidence; it separates fact, inference and proposal.

## Sequencing and requirement mapping

| Requirement | Tasks |
|---|---|
| R1 identity | I1; identity records required in I2–I11 |
| R2 reproduction | I3, I5, I7, I9 |
| R3 correctness | I2, I3, I4, I5, I10 |
| R4 memory/swap | I6, I7, I10 |
| R5 speed | I2, I8, I9, I10 |
| R6 causal proof | I3–I10, I11 |
| R7 report | I11 |

I1 precedes experiment execution. I2 audits trust/inspection before repeated scans.
I3/I4/I5 can advance with bounded non-GPU diagnostics; I6 can proceed with
static allocation geometry. I7 and I9 require their actual production contexts
to be safely admitted. I8 may measure integrity-only work with its full I/O
cost disclosed. I10 combines evidence through controlled interventions; I11
cannot claim closure with unresolved causes. Complete and commit one task at a
time, recording its evidence, failed sabotages, limitations and commit hash.

## Risks and fallbacks

- **Host cannot admit the model:** continue file-only/bounded CPU work and
  feasibility analysis; record the missing production run as blocked. Do not
  loop on unchanged admission or force-load.
- **Both artifacts agree but are wrong:** independently validate reference math,
  config, prompts and sampling rather than promoting the source as an oracle.
- **Reference shares a bug:** use independent known-value cases and deliberate
  indexing/scale/route sabotages before citing coverage.
- **No safe controlled intervention:** retain a hypothesis as unresolved and
  specify the needed external condition; do not claim causation from correlation.
- **Profiling changes timing:** compare uninstrumented timing against separate
  instrumented runs and disclose observed overhead.
- **Host metrics conflict:** exclude unreliable values, retain raw output, and
  state uncertainty. An estimate cannot replace absent physical evidence.
- **Branch/default drift:** rebuild from the frozen tree and fingerprint the
  binary; report branch differences without silently combining implementations.
