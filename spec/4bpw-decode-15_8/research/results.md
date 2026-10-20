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

## Continued work

The user requested new experiments until a useful mechanism is found. F1 tests
preserving the baseline's eight separate FP32 partial sums while partitioning
their computation across smaller scheduling domains, followed by the same ordered
reduction. This preserves a property lost by conventional split-K; feasibility
is still unproven. See `../plan.md` and `../tasks.md`.

The15.8 tok/s target and all quality/memory gates remain open. No product engine
source or default was changed by F0.
