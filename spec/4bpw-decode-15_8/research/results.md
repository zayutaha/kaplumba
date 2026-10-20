# Feasibility results

## F0: the initial roadmap is not qualified for implementation

Tests use unchanged product sources, production-default Metal compilation,
separately compiled baseline/probe libraries and actual Apple M4 Pro GPU output.
The driver and generated additions are preserved beside this file; raw logs are
in `../evidence/f0-*`.

| Proposal | Observed result | Decision |
|---|---|---|
| Native-32 K4 state extraction | CPU262144/GPU262144 basis comparisons agree; MCG65536-state CPU/GPU check agrees. Nevertheless wide Gate/Up raw outputs differ18211/21504 and final half outputs differ43/21504. | Reject this compiled rewrite; integer identity is insufficient. |
| K4 fused finalizer with explicit half casts | Random and real-weight cases match; half-boundary fixtures differ3/1024,38/5376 and175/21504. Example index536: half bits b5ef versus b5f0. | Reject; casts alone do not preserve the complete compiled path. |
| Gate/Up launch grouping, original arithmetic | Raw outputs agree on five shapes and actual layer0 Gate/Up weights with separate input transforms. Final combined real-weight fixture agrees. Final paired screen is−2.002% median, pair range−7.774…9.010%; A/A range−7.366…8.318%. | No demonstrated performance benefit; retain as research evidence. |

The launch-grouping screen uses462,422,016 rotating packed bytes,16 ABBA pairs
and8 A/A controls. Earlier screens changed sign, reinforcing the absence of a
resolved gain. Its weight-byte/timestamp ratio is useful throughput, not a native
DRAM counter. Actual250 GB/s whole-model bandwidth was not measured.

The complete finalizer suite includes five widths, each with randomized,
half-transition/subnormal and signed-zero inputs. Its first random-only screen
looked faster locally, but that timing is not a qualified candidate benefit once
the broader exactness gate fails. It cannot justify implementation or an
end-to-end speed projection.

Actual mutation runs each exit1 with a diagnostic:

- MCG state corruption:65536 differing states.
- Ring neighbor corruption:1536 differing states.
- Omitted Gate FP16 rounding:47 outputs differ at width128.
- Wrong Up transformed-input offset:128 raw outputs differ at K128/N128.

The restored complete run exits0 and explicitly reports rejected native-32 and
finalizer candidates. That exit means the research harness completed, not that
all candidate gates passed. Baseline/probe clone outputs match on all twelve
GEMV fixtures. Full-model generation, fixed-seed sampler regression and production
dispatch integration were not run; no candidate qualified for that stage.

## F1: exact partial partitioning adds cost

All four variants preserve raw/final output on twelve synthetic shapes; corrupt
partial/reordered reduction mutations fail. Full two-kernel cold timings are
mostly1–6% slower. Reject for speed; see `../evidence/f1-*`.

## F2: reuse already prepared transform rows

Actual complete-vector census finds290 repeated transforms per decode step.
Reusing their correct offsets with unchanged K4 and utility PSOs preserves every
tested raw/final stage bit on real layer0 sliding QKV, layer5 full QK and layer0
MLP weights, with random/half-edge/signed-zero synthetic input. Wrong QKV/Up
offsets and missing transform/finalizer grids each fail with a diagnostic.

Two16-pair long rotating screens show sliding-QKV reuse-only gains3.21% and
2.58%; every pair is faster. Full-QK gains1.64%/1.36% and MLP0.70%/0.54% are
smaller relative to A/A variation. These are complete local chains, not whole
model token rates. Geometry alone is not a replicated benefit. Sources,
commands, controls and limitations are in `../implementation_notes.md`; raw
logs are `../evidence/f2-*`.

**Decision:** buffer reuse merits an isolated implementation screen using the
existing32-thread utility geometry. Preserve all preparation/fallback/lifetime
checks and exactness gates. No product integration or default promotion has
occurred. This small mechanism does not close the11.54ms target gap. F3/F4
subsequently collected native evidence and rejected a further exact load change.

## F3/F4: native diagnosis and rejected load exchange

F3 captured the unchanged K4 Gate, Down and KV PSO; native counters/units and
compiler statistics are retained in `../evidence/f3-*`. Replays show substantial
instruction/integer pressure. Replay read rates137–178GiB/s are diagnostic;
they do not establish whole-model250 decimal GB/s.

F4 tested four defined neighbor-word exchanges while retaining ulong/FP code.
All pass loader basis, synthetic raw/final and real-weight fixtures. Seven
actual mutations fail. Cold timings are neutral or slower: even uniform rotate
is neutral on Gate and3.25% slower on Down. Reject these variants. See
`../evidence/f4-*` and the complete notes.

The tested recommendation remains F2 reuse, with integration gated by actual
engine quality/memory and unprofiled application performance. The15.8 tok/s
target and full-model quality/memory gates remain open.
