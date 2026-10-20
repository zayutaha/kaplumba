//! `alu_boost` — what caps the 3 bpw decode GEMV below memory bandwidth?
//!
//! Model-free. The MSL is generated in Rust, so there is no `include_str!`
//! staleness hazard and every body's op count is a property of the generator.
//! Function names are concrete (`arm_seq`, ...) rather than C++ template
//! instantiations, whose names Metal mangles.
//!
//! # Part 1 — the access pattern, the DRAM ceiling, and the decode
//!
//! All arms except `seq` read the trellis with the SHIPPING ring indexing: one
//! 16x16 tile is 24 words at 3 bpw, and each of 32 lanes issues THREE word loads
//! (`j0`, `j1`, `j2`) out of that same 96-byte tile — 96 lane-loads for 24 words.
//! Bytes reported are UNIQUE bytes (tiles x 96), which is what reaches DRAM,
//! because j0/j1/j2 all land inside the tile and are served by L1.
//!
//! | arm | reads | ALU per code | question it answers |
//! |---|---|---|---|
//! | `seq` | coalesced, 1 word/lane, grid-strided | 1 | what is the DRAM ceiling at this footprint? |
//! | `ring3` | j0, j1, j2 | 1 (convert only) | does the ring pattern alone cap below that? |
//! | `ring1` | j0 only | 1 | is the 3-load amplification the cap? |
//! | `decode` | j0, j1, j2 | the real `decode_state_mcg` | what does the decode cost on top? |
//! | `decode2` | j0, j1, j2, two tiles per iteration | the real decode | does more work per iteration help? |
//!
//! `decode_state_mcg` is transcribed from `crates/kernels/src/linear.metal:119-126`;
//! the example checks the transcription against an independent Rust
//! re-implementation and refuses to report timings if they disagree.
//!
//! # Part 2 — the ALU issue ceiling, with an ILP sweep
//!
//! A latency-bound loop reports latency x chains, not issue capability, so the
//! chain count is swept 1..32 and the plateau is the ceiling. The two classes are
//! measured alone and together, at the SAME chain count, so "do the integer and
//! float pipes overlap?" needs no op counting — only wall time.
//!
//! # Reproduce
//!
//! ```sh
//! export CARGO_TARGET_DIR="$PWD/target"
//! cargo build --release -p kaplumba-engine --example alu_boost
//! scripts/gpuq try -- ./target/release/examples/alu_boost
//! ```

use metal::{Device, MTLResourceOptions, MTLSize};
use std::time::Instant;

const GROUPS: u64 = 320;
const TPT: u64 = 256; // 8 simdgroups per threadgroup
const WORDS: u64 = 1 << 26; // 256 MiB = 67.1 M words = 2.797 M tiles of 24 words
const ITERS: u32 = 20_000;

/// One output word per THREAD, so an identity check can see all 32 lanes of every
/// warp. The original arms stored `out[tgid*8 + sg]` from all 32 lanes at once --
/// an address race, and therefore undefined behaviour, which on this hardware
/// left only the winning lane's value observable and 31 of 32 lanes unverifiable.
/// T15's word-map checks need every lane, so every arm now stores per lane.
const OUT_WORDS: usize = (GROUPS * TPT) as usize;

fn tiles() -> u32 {
    (WORDS / 24) as u32
}

/// The real EXL3 mcg decode. Transcribed from `linear.metal:119-126`.
const DECODE_MCG: &str = r#"
static inline float decode_mcg(uint value) {
    value = value * 0xCBAC1FEDu;
    value = 0x3b603b60u ^ (value & 0x8fff8fffu);
    half2 h = as_type<half2>(value);
    return float(h.x + h.y);
}
"#;

/// Shared ring indexing, emitted into every ring arm. Returns nothing: the
/// caller pastes this preamble and then its own body. Identical to the shipping
/// kernel's `exl3_decode8` prologue at ka = 3.
const RING_PREAMBLE: &str = r#"
    constexpr uint KA = 3u;
    constexpr uint RING_WORDS = KA * 8u;
    constexpr uint RING = RING_WORDS * 32u;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint lo = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh = lo % 32u;
    const uint i0 = lo / 32u;
    const uint j0 = i0 >= RING_WORDS ? i0 - RING_WORDS : i0;
    const uint j1 = j0 + 1u >= RING_WORDS ? j0 + 1u - RING_WORDS : j0 + 1u;
    const uint j2 = j1 + 1u >= RING_WORDS ? j1 + 1u - RING_WORDS : j1 + 1u;
"#;

fn arm_seq() -> String {
    r#"
kernel void arm_seq(
    const device uint *packed [[buffer(0)]],
    constant P1 &p [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    // The textbook coalesced stream: one word per lane, grid-strided, with
    // EIGHT independent loads in flight per thread. Without the manual ILP this
    // loop measures load LATENCY, not bandwidth -- it reported 151 GB/s on a box
    // whose own probe reads 238-244 GB/s with the same inputs.
    float acc = 0.0f;
    uint i = gid;
    for (; i + 7u * p.stride < p.words; i += 8u * p.stride) {
        acc += float(packed[i])
             + float(packed[i + p.stride])
             + float(packed[i + 2u * p.stride])
             + float(packed[i + 3u * p.stride])
             + float(packed[i + 4u * p.stride])
             + float(packed[i + 5u * p.stride])
             + float(packed[i + 6u * p.stride])
             + float(packed[i + 7u * p.stride]);
    }
    for (; i < p.words; i += p.stride) acc += float(packed[i]);
    out[gid] = acc;
}
"#
    .to_string()
}

/// What the 8-code body does after the window is built.
#[derive(Clone, Copy, PartialEq)]
enum Body {
    /// 2 extractions, no decode: the cheapest thing that still builds a window.
    WindowOnly,
    /// All 8 extractions, summed as integers: prices the extraction alone.
    ExtractOnly,
    /// The real thing: 8 extractions + 8 `decode_state_mcg`, accumulated in f32.
    Decode,
    /// `decode_state_mcg` but accumulating the half2 in half precision and
    /// converting once. NOT bit-exact -- this is the ceiling probe for removing
    /// the per-code unpack/convert/add (4 ops) and keeping only one HADD2.
    DecodeHalf2Acc,
    /// The SHIPPING window form: 32-bit `A_hi`/`A_lo` from TWO words, 8 fields
    /// as `(x >> k) & 0xffff`, summed as integers, no decode. This is the arm
    /// that prices `extract_v_mcg_32` as written -- the earlier `ExtractOnly`
    /// arm uses a 64-bit window and is NOT the production shape.
    ExtractShift32,
    /// Byte-identical values to `ExtractShift32`, with the six plain fields
    /// written as `extract_bits(...)` so the compiler can pick a single
    /// bit-field-extract instruction per field. If the two arms measure the
    /// same, the compiler was already folding shift+and and there is nothing
    /// to port.
    ExtractBfe32,
    /// `ExtractShift32` plus the real per-field decode (`decode_state_mcg`:
    /// mul, mask+xor, one HADD2) in the SHIPPING 32-bit window form, summed in
    /// f32. The difference against `ExtractShift32` is what the decode step
    /// itself costs when the window is built the way production builds it.
    DecodeX32,
    /// Same as DecodeX32, but force the magic multiply/mask/XOR through two
    /// uint2 expressions rather than one uint4 expression. This isolates
    /// compiler lowering without changing any component value or float order.
    DecodeX32U2,
    /// Shipping-shaped dot calls with nested float2-to-float4 construction.
    DecodeX32Dot,
    /// Same dot calls and input values with scalar float4 construction.
    DecodeX32DotScalar,
}

/// The per-tile MSL body of a `Body` kind, shared by `arm_ring` and the T15
/// chase-loop arms so that "same ALU, different fetch" is a property of the
/// generator, not of two copies of a string.
fn body_msl(k: Body) -> &'static str {
    match k {
        Body::WindowOnly => {
            r#"            const ulong a = ((w0 << 32) | w1) << sh | (sh ? (w2 >> (32u - sh)) : 0ul);
            acc += float(uint(a >> 32u) & 0xffffu) + float(uint(a) & 0xffffu);"#
        }
        Body::ExtractOnly => {
            r#"            const ulong a = ((w0 << 32) | w1) << sh | (sh ? (w2 >> (32u - sh)) : 0ul);
            const ulong c = ((w1 << 32) | w2) << sh;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint sc = (r <= 64u) ? uint(a >> (64u - r)) : uint(c >> (96u - r));
                codes += int(sc & 0xffffu);
            }
            acc += float(codes);"#
        }
        Body::Decode => {
            r#"            const ulong a = ((w0 << 32) | w1) << sh | (sh ? (w2 >> (32u - sh)) : 0ul);
            const ulong c = ((w1 << 32) | w2) << sh;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint sc = (r <= 64u) ? uint(a >> (64u - r)) : uint(c >> (96u - r));
                acc += decode_mcg(sc & 0xffffu);
            }"#
        }
        Body::DecodeHalf2Acc => {
            r#"            const ulong a = ((w0 << 32) | w1) << sh | (sh ? (w2 >> (32u - sh)) : 0ul);
            const ulong c = ((w1 << 32) | w2) << sh;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint sc = (r <= 64u) ? uint(a >> (64u - r)) : uint(c >> (96u - r));
                uint v = (sc & 0xffffu) * 0xCBAC1FEDu;
                v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                hacc += as_type<half2>(v);   // one HADD2, no unpack/cvt/add
            }
            acc += float(hacc.x + hacc.y);"#
        }
        Body::ExtractShift32 => {
            r#"            const uint A_hi = (w0 << sh) | (w1 >> (32u - sh));
            const uint A_lo = w1 << sh;
            const uint4 c0 = uint4((A_hi >> 16) & 0xffffu, (A_hi >> 13) & 0xffffu, (A_hi >> 10) & 0xffffu, (A_hi >> 7) & 0xffffu);
            const uint4 c1 = uint4((A_hi >> 4) & 0xffffu, (A_hi >> 1) & 0xffffu, ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
            codes += int(c0.x + c0.y + c0.z + c0.w + c1.x + c1.y + c1.z + c1.w);
            acc += float(codes);"#
        }
        Body::ExtractBfe32 => {
            r#"            const uint A_hi = (w0 << sh) | (w1 >> (32u - sh));
            const uint A_lo = w1 << sh;
            const uint4 c0 = uint4(extract_bits(A_hi, 16u, 16u), extract_bits(A_hi, 13u, 16u), extract_bits(A_hi, 10u, 16u), extract_bits(A_hi, 7u, 16u));
            const uint4 c1 = uint4(extract_bits(A_hi, 4u, 16u), extract_bits(A_hi, 1u, 16u), ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
            codes += int(c0.x + c0.y + c0.z + c0.w + c1.x + c1.y + c1.z + c1.w);
            acc += float(codes);"#
        }
        Body::DecodeX32 => {
            r#"            const uint A_hi = (w0 << sh) | (w1 >> (32u - sh));
            const uint A_lo = w1 << sh;
            uint4 c0 = uint4((A_hi >> 16) & 0xffffu, (A_hi >> 13) & 0xffffu, (A_hi >> 10) & 0xffffu, (A_hi >> 7) & 0xffffu);
            c0 = 0x3b603b60u ^ ((c0 * 0xCBAC1FEDu) & 0x8fff8fffu);
            const half4 h01 = as_type<half4>(c0.xy), h23 = as_type<half4>(c0.zw);
            const half2 s01 = h01.xz + h01.yw, s23 = h23.xz + h23.yw;
            acc += float(s01.x + s01.y) + float(s23.x + s23.y);
            uint4 c1 = uint4((A_hi >> 4) & 0xffffu, (A_hi >> 1) & 0xffffu, ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
            c1 = 0x3b603b60u ^ ((c1 * 0xCBAC1FEDu) & 0x8fff8fffu);
            const half4 h45 = as_type<half4>(c1.xy), h67 = as_type<half4>(c1.zw);
            const half2 s45 = h45.xz + h45.yw, s67 = h67.xz + h67.yw;
            acc += float(s45.x + s45.y) + float(s67.x + s67.y);"#
        }
        Body::DecodeX32U2 => {
            r#"            const uint A_hi = (w0 << sh) | (w1 >> (32u - sh));
            const uint A_lo = w1 << sh;
            uint4 c0 = uint4((A_hi >> 16) & 0xffffu, (A_hi >> 13) & 0xffffu, (A_hi >> 10) & 0xffffu, (A_hi >> 7) & 0xffffu);
            uint2 c00 = c0.xy, c01 = c0.zw;
            c00 = 0x3b603b60u ^ ((c00 * 0xCBAC1FEDu) & 0x8fff8fffu);
            c01 = 0x3b603b60u ^ ((c01 * 0xCBAC1FEDu) & 0x8fff8fffu);
            c0 = uint4(c00, c01);
            const half4 h01 = as_type<half4>(c0.xy), h23 = as_type<half4>(c0.zw);
            const half2 s01 = h01.xz + h01.yw, s23 = h23.xz + h23.yw;
            acc += float(s01.x + s01.y) + float(s23.x + s23.y);
            uint4 c1 = uint4((A_hi >> 4) & 0xffffu, (A_hi >> 1) & 0xffffu, ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
            uint2 c10 = c1.xy, c11 = c1.zw;
            c10 = 0x3b603b60u ^ ((c10 * 0xCBAC1FEDu) & 0x8fff8fffu);
            c11 = 0x3b603b60u ^ ((c11 * 0xCBAC1FEDu) & 0x8fff8fffu);
            c1 = uint4(c10, c11);
            const half4 h45 = as_type<half4>(c1.xy), h67 = as_type<half4>(c1.zw);
            const half2 s45 = h45.xz + h45.yw, s67 = h67.xz + h67.yw;
            acc += float(s45.x + s45.y) + float(s67.x + s67.y);"#
        }
        Body::DecodeX32Dot => {
            r#"            const uint A_hi = (w0 << sh) | (w1 >> (32u - sh));
            const uint A_lo = w1 << sh;
            uint4 c0 = uint4((A_hi >> 16) & 0xffffu, (A_hi >> 13) & 0xffffu, (A_hi >> 10) & 0xffffu, (A_hi >> 7) & 0xffffu);
            c0 = 0x3b603b60u ^ ((c0 * 0xCBAC1FEDu) & 0x8fff8fffu);
            const half4 h01 = as_type<half4>(c0.xy), h23 = as_type<half4>(c0.zw);
            const half2 s01 = h01.xz + h01.yw, s23 = h23.xz + h23.yw;
            const float4 x = float4(0.75f, float(tid & 7u), -1.25f, 0.5f);
            acc += dot(x, float4(float2(s01), float2(s23)));
            uint4 c1 = uint4((A_hi >> 4) & 0xffffu, (A_hi >> 1) & 0xffffu, ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
            c1 = 0x3b603b60u ^ ((c1 * 0xCBAC1FEDu) & 0x8fff8fffu);
            const half4 h45 = as_type<half4>(c1.xy), h67 = as_type<half4>(c1.zw);
            const half2 s45 = h45.xz + h45.yw, s67 = h67.xz + h67.yw;
            acc += dot(x, float4(float2(s45), float2(s67)));"#
        }
        Body::DecodeX32DotScalar => {
            r#"            const uint A_hi = (w0 << sh) | (w1 >> (32u - sh));
            const uint A_lo = w1 << sh;
            uint4 c0 = uint4((A_hi >> 16) & 0xffffu, (A_hi >> 13) & 0xffffu, (A_hi >> 10) & 0xffffu, (A_hi >> 7) & 0xffffu);
            c0 = 0x3b603b60u ^ ((c0 * 0xCBAC1FEDu) & 0x8fff8fffu);
            const half4 h01 = as_type<half4>(c0.xy), h23 = as_type<half4>(c0.zw);
            const half2 s01 = h01.xz + h01.yw, s23 = h23.xz + h23.yw;
            const float4 x = float4(0.75f, float(tid & 7u), -1.25f, 0.5f);
            acc += dot(x, float4(s01.x, s01.y, s23.x, s23.y));
            uint4 c1 = uint4((A_hi >> 4) & 0xffffu, (A_hi >> 1) & 0xffffu, ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
            c1 = 0x3b603b60u ^ ((c1 * 0xCBAC1FEDu) & 0x8fff8fffu);
            const half4 h45 = as_type<half4>(c1.xy), h67 = as_type<half4>(c1.zw);
            const half2 s45 = h45.xz + h45.yw, s67 = h67.xz + h67.yw;
            acc += dot(x, float4(s45.x, s45.y, s67.x, s67.y));"#
        }
    }
}

/// `(hacc, codes)` declarations for a body kind.
fn body_decls(k: Body) -> (&'static str, &'static str) {
    let hacc = if k == Body::DecodeHalf2Acc {
        "    half2 hacc = half2(0.0h, 0.0h);\n"
    } else {
        ""
    };
    let codes = if matches!(
        k,
        Body::ExtractOnly | Body::ExtractShift32 | Body::ExtractBfe32
    ) {
        "    int codes = 0;\n"
    } else {
        ""
    };
    (hacc, codes)
}

/// The T15 loop skeleton, shared by every word-map arm.
///
/// `ilp` tiles are in flight per iteration, but the per-thread tile ORDER is
/// always `t, t+S, t+2S, ...` — the `tpi=1` shape. That is what makes an
/// `ilp=8` arm **bit-identical** to its `ilp=1` twin (same values, same f32
/// accumulation order) and lets the identity check compare the two directly.
/// `body` is handed the tile expression (`t` or `(t + k * S)`).
fn tile_loop(ilp: u32, body: &dyn Fn(&str) -> String) -> String {
    let mut s = String::new();
    if ilp == 1 {
        s.push_str("    for (uint t = tgid * 8u + sg; t < p.tiles; t += p.groups * 8u) {\n");
        s.push_str(&body("t"));
        s.push_str("    }\n");
    } else {
        s.push_str("    const uint S = p.groups * 8u;\n");
        s.push_str("    uint t = tgid * 8u + sg;\n");
        s.push_str(&format!(
            "    for (; t + {}u * S < p.tiles; t += {ilp}u * S) {{\n",
            ilp - 1
        ));
        s.push_str("        #pragma unroll\n");
        s.push_str(&format!("        for (uint k = 0u; k < {ilp}u; ++k) {{\n"));
        s.push_str(&body("(t + k * S)"));
        s.push_str("        }\n");
        s.push_str("    }\n");
        s.push_str("    for (; t < p.tiles; t += S) {\n");
        s.push_str(&body("t"));
        s.push_str("    }\n");
    }
    s
}

/// One ring/window arm at a chosen **ILP** instead of `tpi`: the same tile
/// assignment as `ilp=1` (so it is bit-comparable with `arm_x32_shift`), with
/// `ilp` independent loads in flight.
/// `loads`: 3 = j0,j1,j2 ; 2 = j0,j1 (the shipping 32-bit window) ; 1 = j0.
fn arm_ring_ilp(name: &str, loads: u32, body_kind: Body, ilp: u32) -> String {
    let body = body_msl(body_kind);
    let (hacc_decl, codes_decl) = body_decls(body_kind);
    let (l0, l1, l2) = if loads == 3 {
        (
            "packed[base + j0]",
            "packed[base + j1]",
            "packed[base + j2]",
        )
    } else if loads == 2 {
        (
            "packed[base + j0]",
            "packed[base + j1]",
            "packed[base + j0]",
        )
    } else {
        (
            "packed[base + j0]",
            "packed[base + j0]",
            "packed[base + j0]",
        )
    };
    let inner = tile_loop(ilp, &|t| {
        format!(
            r#"            const uint base = ({t}) * RING_WORDS;
            const ulong w0 = ulong({l0});
            const ulong w1 = ulong({l1});
            const ulong w2 = ulong({l2});
{body}
"#
        )
    });
    format!(
        r#"
kernel void {name}(
    const device uint *packed [[buffer(0)]],
    constant P1 &p [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{{
{RING_PREAMBLE}
{hacc_decl}{codes_decl}    float acc = 0.0f;
{inner}    out[(tgid * 8u + sg) * 32u + lane] = acc + float(lane);
}}
"#
    )
}

/// `loads`: 3 = j0,j1,j2 ; 1 = j0 only. Kept with its original `tpi` loop so
/// every published number in `spec/decode-alu-rate-18t/` still reproduces.
fn arm_ring(name: &str, loads: u32, body_kind: Body, tiles_per_iter: u32) -> String {
    let body = body_msl(body_kind);
    let (hacc_decl, codes_decl) = body_decls(body_kind);
    // Three separate word loads are needed for the decode body; for the
    // loads-only arms we let the compiler choose, but keep the same count.
    let (l0, l1, l2) = if loads == 3 {
        (
            "packed[base + j0]",
            "packed[base + j1]",
            "packed[base + j2]",
        )
    } else if loads == 2 {
        // The shipping 32-bit window needs exactly two words: `j0` and `j1`.
        (
            "packed[base + j0]",
            "packed[base + j1]",
            "packed[base + j0]",
        )
    } else {
        (
            "packed[base + j0]",
            "packed[base + j0]",
            "packed[base + j0]",
        )
    };

    format!(
        r#"
kernel void {name}(
    const device uint *packed [[buffer(0)]],
    constant P1 &p [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{{
{RING_PREAMBLE}
{hacc_decl}{codes_decl}    float acc = 0.0f;
    for (uint t = (tgid * 8u + sg) * {tiles_per_iter}; t < p.tiles; t += p.groups * 8u * {tiles_per_iter}) {{
        #pragma unroll
        for (uint k = 0u; k < {tiles_per_iter}u; ++k) {{
            const uint base = (t + k) * RING_WORDS;
            const ulong w0 = ulong({l0});
            const ulong w1 = ulong({l1});
            const ulong w2 = ulong({l2});
{body}
        }}
    }}
    out[(tgid * 8u + sg) * 32u + lane] = acc + float(lane);
}}
"#
    )
}

/// The SAME tile assignment and the SAME per-thread accumulation order as
/// `arm_decode`, unrolled four deep with the iteration stride. Because each
/// thread still consumes its own tiles in the same order, the floating-point
/// sum is bit-identical -- unlike the `tpi` arms, which repartition the tiles.
/// This is the shape a bit-exact shipping change would take.
fn arm_decode_u4() -> String {
    let decode_body = |indent: &str, tt: &str| {
        format!(
            r#"{indent}const uint base = ({tt}) * RING_WORDS;
{indent}const ulong w0 = ulong(packed[base + j0]);
{indent}const ulong w1 = ulong(packed[base + j1]);
{indent}const ulong w2 = ulong(packed[base + j2]);
{indent}const ulong a = ((w0 << 32) | w1) << sh | (sh ? (w2 >> (32u - sh)) : 0ul);
{indent}const ulong c = ((w1 << 32) | w2) << sh;
{indent}#pragma unroll
{indent}for (uint i = 0u; i < 8u; ++i) {{
{indent}    const uint r = i * KA + 16u;
{indent}    const uint sc = (r <= 64u) ? uint(a >> (64u - r)) : uint(c >> (96u - r));
{indent}    acc += decode_mcg(sc & 0xffffu);
{indent}}}
"#
        )
    };
    format!(
        r#"
kernel void arm_decode_u4(
    const device uint *packed [[buffer(0)]],
    constant P1 &p [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{{
{RING_PREAMBLE}
    float acc = 0.0f;
    const uint S = p.groups * 8u;
    uint t = tgid * 8u + sg;
    for (; t + 3u * S < p.tiles; t += 4u * S) {{
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {{
{body0}        }}
    }}
    for (; t < p.tiles; t += S) {{
{body1}    }}
    out[(tgid * 8u + sg) * 32u + lane] = acc + float(lane);
}}
"#,
        body0 = decode_body("            ", "(t + k * S)"),
        body1 = decode_body("        ", "t"),
    )
}

/// The body of the shipping 32-bit window form, shared by every `QuadForm` arm
/// so that the four forms differ ONLY in which word each lane asks for.
/// Identical to `Body::ExtractShift32`'s body, with `(wa, wb)` supplied by the
/// caller instead of by two fixed ring loads.
const QUAD_BODY: &str = r#"            const uint A_hi = (wa << sh) | (wb >> (32u - sh));
            const uint A_lo = wb << sh;
            const uint4 c0 = uint4((A_hi >> 16) & 0xffffu, (A_hi >> 13) & 0xffffu, (A_hi >> 10) & 0xffffu, (A_hi >> 7) & 0xffffu);
            const uint4 c1 = uint4((A_hi >> 4) & 0xffffu, (A_hi >> 1) & 0xffffu, ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
            codes += int(c0.x + c0.y + c0.z + c0.w + c1.x + c1.y + c1.z + c1.w);
            acc += float(codes);"#;

/// Which word each lane asks for, in the *shipping* 3 bpw ring of
/// `linear_gemv_ishizuki_k3_colmajor_2col_sk2` (`linear_repacked.metal:4145`;
/// load map `:4169-4176`, window `:4258`).
///
/// Per lane `l`, quad `g = l >> 2`, `q = l & 3`:
///
/// * `sh = (24*l + 755) % 32` = `{19, 11, 3, 27}[q]` (the preamble's `sh`);
/// * the window needs exactly two *logical* words,
///   `hi0 = ((24*l + 755) / 32) % 24` and `hi0 + 1` (the preamble's `j0`, `j1`);
/// * the shipping kernel loads ONE word per lane, `own = (3g + q + 23) % 24` --
///   which is `hi0` for `q < 3` and `hi0 + 1` for `q == 3` -- and gets the other
///   with one quad-scope `quad_shuffle` from lane `q + 1` (`q == 3` reads lane 2).
///
/// Quad `g`'s four loads are `{3g+23, 3g+24, 3g+25, 3g+26} % 24`, i.e. four
/// consecutive words, and that run is EXACTLY the quad's needed set: the load
/// count and the coverage are fixed by the frozen window geometry, not by the
/// storage order. Consecutive quads overlap at one word, so the warp's 32
/// lane-loads cover the tile's 24 words with exactly 8 duplicates
/// (2, 5, 8, 11, 14, 17, 20, 23).
#[derive(Clone, Copy, PartialEq)]
enum QuadForm {
    /// The shipped form: one load per lane + one quad shuffle. 32 requests per
    /// 96 B tile.
    Shipping,
    /// One compact 24-load coverage of the same tile: lanes 0..23 load words
    /// 0..23 (lanes 24..31 issue no request), and both window words arrive by
    /// warp-scope `simd_shuffle` from the lane that holds them. Same values,
    /// 24 requests instead of 32, one extra shuffle per lane.
    Coalesced24,
    /// `Shipping` with the tile stored ROTATED by 6 words (`packed_rot[p] =
    /// packed[(p + 6) % 24]` inside every 96 B tile): the ring's single
    /// address-space wrap moves from quad 0 to quad 6. Same bytes per tile, same
    /// request count, same values -- but only when read from the permuted copy.
    Rotated6,
    /// `Shipping`'s exact request map (one own-word load per lane, no request
    /// moves), with the window words fetched by TWO warp-scope `simd_shuffle`s
    /// instead of one quad shuffle. Exists only to price a warp shuffle against a
    /// quad shuffle at a fixed request stream; `Coalesced24` minus this arm is
    /// then the pure request-count effect (24 vs 32).
    ShippingShuf2,
}

/// One `QuadForm` arm, at a chosen ILP and with the same per-thread tile order
/// as `arm_ring`'s `tpi=1` arms, so its values are bit-comparable with
/// `arm_x32_shift` (same body, same ALU, same accumulation order) and the only
/// moving part is the word-to-lane map.
fn arm_quad(name: &str, form: QuadForm, ilp: u32) -> String {
    let (preamble, load) = match form {
        QuadForm::Shipping | QuadForm::Rotated6 => {
            // +18 ≡ −6 (mod 24): read logical word `w` from physical word
            // `(w - 6) % 24`, which is where `packed_rot` put it.
            let rot = if form == QuadForm::Rotated6 { 18 } else { 0 };
            (
                format!(
                    "    const uint q_lane = lane & 3u;\n    const uint g_lane = lane >> 2u;\n    \
                     const bool last_q = q_lane == 3u;\n    \
                     const uint nb_lane = last_q ? 2u : q_lane + 1u;\n    \
                     const uint own_i = (3u * g_lane + q_lane + 23u + {rot}u) % RING_WORDS;\n"
                ),
                r#"            const uint own_w = packed[base + own_i];
            const uint nb_w = quad_shuffle(own_w, ushort(nb_lane));
            const uint wa = last_q ? nb_w : own_w;
            const uint wb = last_q ? own_w : nb_w;
"#
                .to_string(),
            )
        }
        QuadForm::ShippingShuf2 => (
            String::from(
                "    const uint q_lane = lane & 3u;\n    const uint g_lane = lane >> 2u;\n    \
                 const uint s_hi = q_lane < 3u ? q_lane : 2u;\n    \
                 const uint own_i = (3u * g_lane + q_lane + 23u) % RING_WORDS;\n",
            ),
            r#"            const uint own_w = packed[base + own_i];
            const uint qbase = lane & ~3u;
            const uint wa = simd_shuffle(own_w, ushort(qbase | s_hi));
            const uint wb = simd_shuffle(own_w, ushort(qbase | (s_hi + 1u)));
"#
            .to_string(),
        ),
        QuadForm::Coalesced24 => (
            String::new(),
            r#"            uint own_w = 0u;
            if (lane < RING_WORDS) { own_w = packed[base + lane]; }
            const uint wa = simd_shuffle(own_w, ushort(j0));
            const uint wb = simd_shuffle(own_w, ushort(j1));
"#
            .to_string(),
        ),
    };
    let inner = tile_loop(ilp, &|t| {
        format!(
            r#"            const uint base = ({t}) * RING_WORDS;
{load}{QUAD_BODY}
"#
        )
    });
    format!(
        r#"
kernel void {name}(
    const device uint *packed [[buffer(0)]],
    constant P1 &p [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{{
{RING_PREAMBLE}{preamble}    int codes = 0;
    float acc = 0.0f;
{inner}    out[(tgid * 8u + sg) * 32u + lane] = acc + float(lane);
}}
"#
    )
}

/// Coalesced 96 B tiles, one word per lane, EVERY word of the tile requested
/// (24 unique words) plus eight duplicate requests — the same request set as
/// `arm_ring1`, but with the tile's words in lane order instead of the ring's
/// `j0` map. At `ilp` loads in flight it decides whether the 96 B tile itself
/// (3 sectors, 24 unique words per warp-instruction) caps the read rate below
/// `arm_seq`'s 128 B, or whether the ring arms' deficit was their latency.
fn arm_seq96(name: &str, ilp: u32) -> String {
    let inner = tile_loop(ilp, &|t| {
        format!(
            r#"            acc += float(packed[({t}) * 24u + w]);
"#
        )
    });
    format!(
        r#"
kernel void {name}(
    const device uint *packed [[buffer(0)]],
    constant P1 &p [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{{
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    // 24 unique words inside the 96 B tile at `t`; lanes 24..31 duplicate the
    // tile's first eight words, so the warp's request SET is the whole tile --
    // identical unique bytes and request count to `arm_ring1`.
    const uint w = lane < 24u ? lane : lane - 24u;
    float acc = 0.0f;
{inner}    out[(tgid * 8u + sg) * 32u + lane] = acc + float(lane);
}}
"#
    )
}

/// Emit one part-2 kind. Every chain is an independent accumulator in a
/// `#pragma unroll` loop with literal indices, so it stays in registers and the
/// ILP is exactly the chain count.
/// `mode`: 0 = the shipped 3-op int chain (mul, mask+xor, xor) ; 1 = multiply
/// only ; 2 = integer add only ; 3 = mask+xor only. 1/2/3 exist to price the
/// multiplier on its own: the decode's per-field work is ONE multiply plus two
/// cheap bitwise ops, and whether that multiply is full rate decides whether any
/// multiply-count reduction (copilot round 1, H2 / rolling product) can pay.
fn p2_kind(name: &str, nin: usize, nfp: usize, mode: u32) -> String {
    let mut body = String::new();
    // T2: the first version of this generator emitted, per chain,
    //
    //     su[c] = su[c] * K;  su[c] = C ^ (su[c] & M);
    //
    // which is a DEPENDENT pair -- the xor needs the multiply's result -- so
    // the arm measured `chain_latency x chains`, not issue capability. That is
    // why `p2_int*` scaled as n^2 (4->26.7 ms, 8->106.8, 16->428.6, 32->1759)
    // and why `spec/alu-boost/findings.md §4` correctly declared the whole
    // integer half of this probe untrustworthy. The fix is a second independent
    // operand per chain: the xor's input comes from a DIFFERENT register than
    // the multiply's, so within a chain the two ops are unordered and across
    // chains nothing is shared. Every op still feeds `out`, so none is dead.
    if mode == 0 || mode == 1 {
        for c in 0..nin {
            body.push_str(&format!("            su[c] = su[c] * 0xCBAC1FEDu;\n"));
        }
    }
    if mode == 0 || mode == 2 {
        for c in 0..nin {
            body.push_str(&format!("            su[c] = su[c] + 0xCBAC1FEDu;\n"));
        }
    }
    if mode == 0 || mode == 3 {
        for c in 0..nin {
            body.push_str(&format!(
                "            su[c] = 0x3b603b60u ^ (su[c] & 0x8fff8fffu);\n"
            ));
        }
    }
    // Two operands per chain is enough to break the dependency, but it COSTS a
    // second live register per chain. 16 chains x 2 uints = 32 registers before
    // anything else, which spills on this machine: the first attempt at this
    // repair doubled the array width and the arms then scaled as n^2 again with
    // ~5.7 G warp-instr/s FLAT across 4..32 chains -- the signature of local
    // memory traffic, not of issue width. Spilling looks exactly like a slow
    // machine.
    //
    // The fix is to get the same instruction-ordering freedom out of ONE array:
    // iterate the two ops as separate loops over the same chains, so within one
    // op every chain is independent (that is the ILP the probe is measuring)
    // and only `nin` registers are live at a time. Two loops over the same
    // registers beat two arrays.
    for c in 0..nfp {
        body.push_str(&format!(
            "            fa[{c}] = fma(fa[{c}], fm, fc);\n\
             fa[{c}] = fma(fa[{c}], fm, fc);\n"
        ));
    }
    let n = nin.max(1);
    let nf = nfp.max(1);
    let ni = nin.max(1);
    let su_decl = if nin == 0 {
        "uint su[1] = { 0u };".to_string()
    } else {
        format!("uint su[{nin}];")
    };
    let su_init = if nin == 0 {
        String::new()
    } else {
        format!(
            "    #pragma unroll\n    for (uint c = 0u; c < {nin}u; ++c) su[c] = 0x12345678u + tid * 2654435761u + c;\n"
        )
    };
    format!(
        r#"
kernel void {name}(
    device float *out [[buffer(0)]],
    constant uint &iters [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{{
    {su_decl}
{su_init}    float fa[{nf}];
    #pragma unroll
    for (uint c = 0u; c < {nf}u; ++c) fa[c] = float(tid) * 0.001f + float(c) + 1.0f;
    const float fm = 1.0009765625f;
    const float fc = 0.0001220703125f;
    float acc = 0.0f;
    for (uint i = 0u; i < iters; ++i) {{
        #pragma unroll
        for (uint c = 0u; c < {n}u; ++c) {{
{body}        }}
    }}
    #pragma unroll
    for (uint c = 0u; c < {nf}u; ++c) acc += fa[c];
    #pragma unroll
    for (uint c = 0u; c < {ni}u; ++c) acc += float(su[c]);
    out[tid] = acc;
}}
"#
    )
}

fn msl() -> String {
    let mut s = String::new();
    s.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
    s.push_str("struct P1 { uint tiles; uint groups; uint words; uint stride; };\n");
    s.push_str(DECODE_MCG);
    s.push_str(&arm_seq());
    s.push_str(&arm_ring("arm_ring3", 3, Body::WindowOnly, 1));
    s.push_str(&arm_ring("arm_ring1", 1, Body::WindowOnly, 1));
    s.push_str(&arm_ring("arm_extract", 3, Body::ExtractOnly, 1));
    s.push_str(&arm_ring("arm_decode", 3, Body::Decode, 1));
    s.push_str(&arm_ring("arm_decode2", 3, Body::Decode, 2));
    s.push_str(&arm_ring("arm_decode4", 3, Body::Decode, 4));
    s.push_str(&arm_ring("arm_decode8", 3, Body::Decode, 8));
    s.push_str(&arm_decode_u4());
    s.push_str(&arm_ring("arm_decode_h2", 3, Body::DecodeHalf2Acc, 1));
    s.push_str(&arm_ring("arm_x32_shift", 2, Body::ExtractShift32, 1));
    s.push_str(&arm_ring("arm_x32_bfe", 2, Body::ExtractBfe32, 1));
    s.push_str(&arm_ring("arm_x32_decode", 2, Body::DecodeX32, 1));
    s.push_str(&arm_ring("arm_x32_decode_u2", 2, Body::DecodeX32U2, 1));
    s.push_str(&arm_ring_ilp("arm_x32_decode8x", 2, Body::DecodeX32, 8));
    s.push_str(&arm_ring("arm_x32_decode_dot", 2, Body::DecodeX32Dot, 1));
    s.push_str(&arm_ring(
        "arm_x32_decode_dot_scalar",
        2,
        Body::DecodeX32DotScalar,
        1,
    ));
    // ------------------------------------------------------------- T15 ---
    // Which bytes does each lane ASK FOR? Every T15 arm carries the shipping
    // 32-bit window ALU (`QUAD_BODY` = `Body::ExtractShift32`), the shipping
    // lane->code map and the shipping f32 accumulation order; only the fetch
    // moves. `_1` arms are the T3-comparable shape (one load in flight, the
    // same `tpi=1` loop as `arm_x32_shift`); `_8x` arms hold eight independent
    // loads in flight on the SAME per-thread tile order, so they are
    // bit-identical to their `_1` twin AND to `arm_x32_shift`, and they are the
    // production-like regime (the shipping k-loop holds 8 loads in flight).
    s.push_str(&arm_ring_ilp("arm_ring1_8x", 1, Body::WindowOnly, 8));
    s.push_str(&arm_ring_ilp("arm_x32_8x", 2, Body::ExtractShift32, 8));
    for ilp in [1u32, 8] {
        let suf = if ilp == 1 { "1x" } else { "8x" };
        s.push_str(&arm_seq96(&format!("arm_seq96_{suf}"), ilp));
        s.push_str(&arm_quad(
            &format!("arm_q32_{suf}"),
            QuadForm::Shipping,
            ilp,
        ));
        s.push_str(&arm_quad(
            &format!("arm_q24_{suf}"),
            QuadForm::Coalesced24,
            ilp,
        ));
        s.push_str(&arm_quad(
            &format!("arm_qrot_{suf}"),
            QuadForm::Rotated6,
            ilp,
        ));
    }
    s.push_str(&arm_quad("arm_q32_s2", QuadForm::ShippingShuf2, 1));
    for (name, ni, nf, mode) in [
        ("p2_int4", 4, 0, 0u32),
        ("p2_int8", 8, 0, 0),
        ("p2_int16", 16, 0, 0),
        ("p2_int32", 32, 0, 0),
        ("p2_fp4", 0, 4, 0),
        ("p2_fp8", 0, 8, 0),
        ("p2_fp16", 0, 16, 0),
        ("p2_fp32", 0, 32, 0),
        ("p2_mix16", 16, 16, 0),
        ("p2_mix32", 32, 32, 0),
        ("p2_mul16", 16, 0, 1),
        ("p2_mul32", 32, 0, 1),
        ("p2_add16", 16, 0, 2),
        ("p2_ax16", 16, 0, 3),
    ] {
        s.push_str(&p2_kind(name, ni, nf, mode));
    }
    s
}

// ---------------------------------------------------------------- half math --
// The decode emits `float(h.x + h.y)`, i.e. a binary16 add widened to f32, so the
// reference needs a real round-to-nearest-even binary16.

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let mut e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut hm = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (hm & 1) == 1) {
            hm += 1;
        }
        return sign | hm;
    }
    let mut hm = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (hm & 1) == 1) {
        hm += 1;
        if hm == 0x400 {
            hm = 0;
            e += 1;
            if e >= 31 {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((e as u16) << 10) | hm
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -1;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        return f32::from_bits(sign | (((127 - 15 + 1 + e) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

fn decode_mcg_ref(value: u32) -> f32 {
    let v = value.wrapping_mul(0xCBAC_1FED);
    let w = 0x3b60_3b60u32 ^ (v & 0x8fff_8fff);
    let lo = f16_to_f32((w & 0xffff) as u16);
    let hi = f16_to_f32((w >> 16) as u16);
    // `h.x + h.y` is a binary16 add in MSL, not an f32 one.
    f16_to_f32(f32_to_f16(lo + hi))
}

fn main() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(&msl(), &metal::CompileOptions::new())
        .expect("compile generated MSL");

    let tiles = tiles();
    let mut packed_data: Vec<u32> = Vec::with_capacity(WORDS as usize);
    let mut st = 0x1234_5678u32;
    for _ in 0..WORDS {
        st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        packed_data.push(st);
    }
    let packed = device.new_buffer_with_data(
        packed_data.as_ptr() as *const _,
        WORDS * 4,
        MTLResourceOptions::StorageModeShared,
    );
    // SIZED for the widest writer: `arm_seq` stores out[gid] with gid up to
    // GROUPS*TPT-1. Sizing this for GROUPS*8 wrote ~320 KiB past the end of the
    // buffer and faulted the command buffer, which `wait_until_completed`
    // reports as an instant completion -- a bogus 1.7 TB/s "DRAM ceiling".
    let out = device.new_buffer(GROUPS * TPT * 4, MTLResourceOptions::StorageModeShared);
    let p1buf = device.new_buffer(16, MTLResourceOptions::StorageModeShared);

    // Verify the decode transcription BEFORE timing anything.
    {
        let f = lib.get_function("arm_decode", None).expect("arm_decode");
        let st2 = device.new_compute_pipeline_state_with_function(&f).unwrap();
        set_p1(&p1buf, 1, 1, WORDS as u32, (GROUPS * 8 * TPT) as u32);
        let cb = queue.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(&st2);
        e.set_buffer(0, Some(&packed), 0);
        e.set_buffer(1, Some(&p1buf), 0);
        e.set_buffer(2, Some(&out), 0);
        e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        const KA: usize = 3;
        const RING_WORDS: usize = KA * 8;
        const RING: usize = RING_WORDS * 32;
        let lane = 0usize;
        let lo = (lane * 8 + 1) * KA + RING - 16;
        let sh = (lo % 32) as u32;
        let i0 = lo / 32;
        let j0 = i0 % RING_WORDS;
        let j1 = (j0 + 1) % RING_WORDS;
        let j2 = (j1 + 1) % RING_WORDS;
        let w0 = packed_data[j0] as u64;
        let w1 = packed_data[j1] as u64;
        let w2 = packed_data[j2] as u64;
        let a = (((w0 << 32) | w1) << sh) | if sh > 0 { w2 >> (32 - sh) } else { 0 };
        let mut expect = 0.0f64;
        for i in 0..8usize {
            let r = i * KA + 16;
            let s = (a >> (64 - r)) as u32;
            expect += decode_mcg_ref(s & 0xffff) as f64;
        }
        let got = unsafe { *(out.contents() as *const f32) } as f64;
        let diff = (got - expect).abs();
        println!(
            "  [check] decode lane0 tile0   kernel {got:.9}  rust {expect:.9}  |d| {diff:.3e}"
        );
        assert!(diff < 1e-6, "decode transcription does NOT match: {diff}");
        println!("  [check] decode transcription verified against independent Rust reference");
    }

    // ---------------------------------------------------------------- T15 ---
    // The per-lane load/need table, derived on the CPU and pinned against the
    // shipping kernel's own source text. This is the map every T15 fetch arm
    // reimplements; if the kernel's map moves, this fails loudly instead of
    // letting the arms measure something else.
    {
        const KERNEL_SRC: &str = include_str!("../../kernels/src/linear_repacked.metal");
        for needle in [
            "const uint lo0 = (lane * 8u + 1u) * 3u + RING - 16u;",
            "const uint sh0 = lo0 % 32u;",
            "uint word = 3u * (lane >> 2u) + quad_lane + 23u;",
            "const uint target_lane = quad_lane == 3u ? 2u : quad_lane + 1u;",
            "const bool last_lane = quad_lane == 3u;",
        ] {
            assert!(
                KERNEL_SRC.contains(needle),
                "shipping kernel no longer contains {needle:?}: the T15 load map is stale"
            );
        }
        const RW: u32 = 24; // RING_WORDS = KA*8 = 24 at 3 bpw
        let mut count = [0u32; RW as usize];
        println!("  [check] per lane: q  sh  needs(j0,j1)  loads(own<-nb_lane)  unique words/tile");
        for lane in 0..32u32 {
            let q = lane & 3;
            let g = lane >> 2;
            let lo = (lane * 8 + 1) * 3 + 24 * 32 - 16;
            let sh = lo % 32;
            let j0 = (lo / 32) % RW;
            let j1 = (j0 + 1) % RW;
            let own = (3 * g + q + 23) % RW;
            let nb_lane = if q == 3 { 2 } else { q + 1 };
            let nb = (3 * g + nb_lane + 23) % RW;
            let (wa, wb) = if q == 3 { (nb, own) } else { (own, nb) };
            assert_eq!(
                (wa, wb),
                (j0, j1),
                "lane {lane}: the shipping fetch does not deliver the lane's needs"
            );
            assert_eq!(sh, [19, 11, 3, 27][q as usize], "lane {lane}: sh");
            assert!(
                j0 < 24 && j1 < 24,
                "lane {lane}: need beyond lane 23 (no source)"
            );
            count[own as usize] += 1;
            println!(
                "    lane {lane:>2}  q{q}  sh={sh:>2}  needs=({j0:>2},{j1:>2})  own={own:>2} from lane{laneb:>2}  ({wa:>2},{wb:>2})",
                laneb = if q == 3 { 2 } else { q + 1 }
            );
        }
        let dupes: Vec<u32> = (0..RW).filter(|w| count[*w as usize] == 2).collect();
        let missing: Vec<u32> = (0..RW).filter(|w| count[*w as usize] == 0).collect();
        assert!(missing.is_empty(), "words never requested: {missing:?}");
        assert_eq!(
            dupes,
            vec![2, 5, 8, 11, 14, 17, 20, 23],
            "unexpected duplicate multiset"
        );
        assert_eq!(count.iter().sum::<u32>(), 32);
        println!(
            "  [check] shipping map: 32 requests / 24 unique words (amp 1.333), \
             duplicates {dupes:?}; Coalesced24: 24 requests, amp 1.000"
        );
    }

    // words -- `packed_rot[t*24 + p] = packed[t*24 + (p + 6) % 24]`. A pure
    // permutation INSIDE each tile: no byte is duplicated, no byte is added, the
    // tile size and stride are untouched. It is the cheapest repack there is, and
    // it is what `QuadForm::Rotated6` reads. The tail slack exists because the
    // tpi>1 arms run a few tiles past `p.tiles` (same overshoot the shipping
    // `arm_decode8` has always had).
    let packed_rot = device.new_buffer(WORDS * 4 + 4096, MTLResourceOptions::StorageModeShared);
    unsafe {
        let src = packed.contents() as *const u32;
        let dst = packed_rot.contents() as *mut u32;
        for t in 0..(WORDS / 24) as u64 {
            for p in 0..24u64 {
                *dst.add((t * 24 + p) as usize) = *src.add((t * 24 + (p + 6) % 24) as usize);
            }
        }
    }
    // The host-side copy is dead now and this box is memory-tight.
    drop(packed_data);

    // Bit-exactness checks. Same values + same per-thread tile order => the two
    // arms must agree word for word; if they do not, the fetch is not the map
    // it claims and the rate it reports is not a shippable change.
    // Every T15 candidate is checked against the arm it claims to reproduce.
    {
        let pairs: [(&str, &str); 12] = [
            ("arm_decode", "arm_decode_u4"),
            ("arm_x32_shift", "arm_x32_bfe"),
            ("arm_x32_decode", "arm_x32_decode_u2"),
            ("arm_x32_decode_dot", "arm_x32_decode_dot_scalar"),
            ("arm_ring1", "arm_ring1_8x"),
            ("arm_seq96_1x", "arm_seq96_8x"),
            ("arm_x32_shift", "arm_x32_8x"),
            ("arm_x32_shift", "arm_q32_1x"),
            ("arm_x32_shift", "arm_q32_s2"),
            ("arm_x32_shift", "arm_q32_8x"),
            ("arm_x32_shift", "arm_q24_1x"),
            ("arm_x32_shift", "arm_q24_8x"),
        ];
        let rot_pairs: [(&str, &str); 2] = [
            ("arm_x32_shift", "arm_qrot_1x"),
            ("arm_x32_shift", "arm_qrot_8x"),
        ];
        let mut failed = 0usize;
        for (a, b) in pairs.iter().chain(rot_pairs.iter()) {
            let mut outs: Vec<Vec<u32>> = Vec::new();
            for name in [a, b] {
                let f = lib.get_function(name, None).expect(name);
                let st2 = device.new_compute_pipeline_state_with_function(&f).unwrap();
                // Sized for the widest writer: one word per THREAD. A 2560-word
                // buffer here wrote ~317 KiB past the end (the fault mode the
                // comment on `out` above records: a bogus 1.6 TB/s "ceiling").
                let cbbuf =
                    device.new_buffer(OUT_WORDS as u64 * 4, MTLResourceOptions::StorageModeShared);
                set_p1(
                    &p1buf,
                    tiles,
                    GROUPS as u32,
                    WORDS as u32,
                    (GROUPS * TPT) as u32,
                );
                let src = if name.contains("qrot") {
                    &packed_rot
                } else {
                    &packed
                };
                let cb = queue.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(&st2);
                e.set_buffer(0, Some(src), 0);
                e.set_buffer(1, Some(&p1buf), 0);
                e.set_buffer(2, Some(&cbbuf), 0);
                e.dispatch_thread_groups(MTLSize::new(GROUPS, 1, 1), MTLSize::new(TPT, 1, 1));
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let p = cbbuf.contents() as *const u32;
                outs.push(unsafe { std::slice::from_raw_parts(p, OUT_WORDS) }.to_vec());
            }
            let differing = outs[0]
                .iter()
                .zip(outs[1].iter())
                .filter(|(a, b)| a != b)
                .count();
            if differing != 0 {
                failed += 1;
            }
            println!(
                "  [check] {a} vs {b} over {OUT_WORDS} lane-words: {differing} differ  -> {}",
                if differing == 0 {
                    "BIT-EXACT (shippable under no-quality-loss)"
                } else {
                    "NOT bit-exact"
                }
            );
            assert_eq!(differing, 0, "{a} vs {b} is not bit-exact");
        }
        println!(
            "  [check] {failed} of {} pairs differ (all must be 0)",
            pairs.len() + rot_pairs.len()
        );
    }

    // ------------------------------------------------------------ part 1 ---
    println!();
    println!(
        "part 1 — {:.1} MiB unique bytes ({tiles} tiles of 96 B), medians of 7",
        tiles as f64 * 96.0 / 1048576.0
    );
    println!(
        "  {:<12} {:>9} {:>9} {:>9}   {}",
        "arm", "ms", "GB/s", "ns/tile", "what it does"
    );
    // `true` in the third slot = the arm reads the rotated copy (`packed_rot`).
    let arms = [
        (
            "arm_seq",
            "coalesced 1 word/lane, 8-way ILP — the DRAM ceiling",
            false,
        ),
        (
            "arm_ring1",
            "ring pattern, 1 load/lane/tile, window only",
            false,
        ),
        (
            "arm_ring3",
            "ring pattern, 3 loads/lane/tile, window only",
            false,
        ),
        (
            "arm_extract",
            "ring pattern + all 8 extractions, NO decode",
            false,
        ),
        (
            "arm_decode",
            "ring pattern + REAL decode (the shipping shape)",
            false,
        ),
        ("arm_decode2", "real decode, 2 tiles/lane/iteration", false),
        ("arm_decode4", "real decode, 4 tiles/lane/iteration", false),
        (
            "arm_decode8",
            "real decode, 8 tiles/lane/iteration (repartitions)",
            false,
        ),
        (
            "arm_decode_u4",
            "real decode, 4-deep unroll, SAME mapping (bit-exact)",
            false,
        ),
        (
            "arm_decode_h2",
            "decode, half2 accumulator (NOT bit-exact: a ceiling)",
            false,
        ),
        (
            "arm_x32_shift",
            "2-word shipping window, 8x (>>k)&0xffff, NO decode [T15 reference]",
            false,
        ),
        (
            "arm_x32_bfe",
            "same values via extract_bits() -- is shift+and already folded?",
            false,
        ),
        (
            "arm_x32_decode",
            "shipping window + REAL decode per field (the production op mix)",
            false,
        ),
        (
            "arm_x32_decode_u2",
            "same decode with two uint2 multiply/mask/XOR expressions",
            false,
        ),
        (
            "arm_x32_decode8x",
            "shipping decode with 8 tiles in flight (matched to x32_8x)",
            false,
        ),
        (
            "arm_x32_decode_dot",
            "shipping float2-to-float4 construction around dot",
            false,
        ),
        (
            "arm_x32_decode_dot_scalar",
            "same dot with scalar float4 construction",
            false,
        ),
        // ---- T15: which bytes does each lane ask for? ----
        (
            "arm_ring1_8x",
            "ring map, 1 load/tile, 8 tiles in flight (vs arm_ring1)",
            false,
        ),
        (
            "arm_x32_8x",
            "shipping 2-word window, 8 tiles in flight (vs arm_x32_shift)",
            false,
        ),
        (
            "arm_seq96_1x",
            "96 B tiles, 24 words in lane order, 1 in flight",
            false,
        ),
        (
            "arm_seq96_8x",
            "96 B tiles, 24 words in lane order, 8 in flight",
            false,
        ),
        (
            "arm_q32_1x",
            "SHIPPING map: 1 load + 1 quad shuffle, 32 req/tile",
            false,
        ),
        (
            "arm_q32_s2",
            "shipping map, 2 warp shuffles instead of 1 quad shuffle",
            false,
        ),
        ("arm_q32_8x", "shipping map at 8 tiles in flight", false),
        (
            "arm_q24_1x",
            "REQUEST FLOOR: 24 clean loads + 2 warp shuffles",
            false,
        ),
        ("arm_q24_8x", "request floor at 8 tiles in flight", false),
        (
            "arm_qrot_1x",
            "shipping map on the 6-word-ROTATED copy (wrap moves)",
            true,
        ),
        ("arm_qrot_8x", "rotated copy at 8 tiles in flight", true),
    ];
    let mut gbs = vec![0.0f64; arms.len()];
    let mut per_arm: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
    let mut states: Vec<metal::ComputePipelineState> = Vec::new();
    for (name, _, _) in &arms {
        let f = lib
            .get_function(name, None)
            .unwrap_or_else(|_| panic!("{name} missing; have {:?}", lib.function_names()));
        states.push(device.new_compute_pipeline_state_with_function(&f).unwrap());
    }
    let threads = (GROUPS * TPT) as u32;
    set_p1(&p1buf, tiles, GROUPS as u32, WORDS as u32, threads);
    // INTERLEAVED rounds: one pass over every arm per round. Two sequential
    // sweeps of this same code drifted 10% apart on `arm_seq` alone
    // (189.7 -> 210.4 GB/s), so a non-interleaved comparison here is worthless.
    const ROUNDS: usize = 9;
    for _round in 0..ROUNDS {
        for (k, (_, _, use_rot)) in arms.iter().enumerate() {
            let cb = queue.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&states[k]);
            e.set_buffer(0, Some(if *use_rot { &packed_rot } else { &packed }), 0);
            e.set_buffer(1, Some(&p1buf), 0);
            e.set_buffer(2, Some(&out), 0);
            e.dispatch_thread_groups(MTLSize::new(GROUPS, 1, 1), MTLSize::new(TPT, 1, 1));
            e.end_encoding();
            let t = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            per_arm[k].push(t.elapsed().as_secs_f64());
        }
    }
    let decode8 = arms
        .iter()
        .position(|(name, _, _)| *name == "arm_x32_decode8x")
        .expect("decode8 arm");
    let nodecode8 = arms
        .iter()
        .position(|(name, _, _)| *name == "arm_x32_8x")
        .expect("nodecode8 arm");
    let paired_decode_over_nodecode: Vec<f64> = per_arm[decode8]
        .iter()
        .zip(&per_arm[nodecode8])
        .map(|(decode, nodecode)| decode / nodecode)
        .collect();
    let mut sorted_paired_ratios = paired_decode_over_nodecode.clone();
    sorted_paired_ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for (k, (name, note, _)) in arms.iter().enumerate() {
        let times = &mut per_arm[k];
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = times[times.len() / 2];
        let bytes = if *name == "arm_seq" {
            WORDS as f64 * 4.0
        } else {
            tiles as f64 * 96.0
        };
        gbs[k] = bytes / m / 1e9;
        // A deleted loop reported 1624 GB/s here once (`spec/decode-alu-rate-18t`
        // T3). The DRAM wall measured on this box is 253 GB/s, so anything above
        // 256 GB/s is not a fast arm, it is an absent one.
        assert!(
            gbs[k] < 256.0,
            "{name}: {:.1} GB/s is above the DRAM wall -- the loop was optimised away",
            gbs[k]
        );
        println!(
            "  {:<13} {:>9.3} {:>9.1} {:>9.3}   {}   [spread {:.3}-{:.3}]",
            name,
            m * 1e3,
            gbs[k],
            m * 1e9 / tiles as f64,
            note,
            times[0] * 1e3,
            times[times.len() - 1] * 1e3
        );
    }
    {
        let s = &per_arm[0];
        let (lo, hi) = (s[0], s[s.len() - 1]);
        println!(
            "  [control] arm_seq across {ROUNDS} interleaved rounds: {:.3}-{:.3} ms = {:.1}% drift",
            lo * 1e3,
            hi * 1e3,
            100.0 * (hi / lo - 1.0)
        );
    }
    println!(
        "  [paired T2 screen] decode8x / no-decode8x per-round ratios: {:?}; median {:.3}x",
        paired_decode_over_nodecode
            .iter()
            .map(|ratio| format!("{ratio:.3}"))
            .collect::<Vec<_>>(),
        sorted_paired_ratios[ROUNDS / 2]
    );
    let G = |n: &str| -> f64 { gbs[arms.iter().position(|(a, _, _)| *a == n).unwrap()] };
    println!();
    println!(
        "  DRAM ceiling (seq)                  {:.1} GB/s",
        G("arm_seq")
    );
    println!(
        "  ring pattern alone (ring3)          {:.1} GB/s  = {:.0}% of seq   [pattern costs {:.0}%]",
        G("arm_ring3"),
        100.0 * G("arm_ring3") / G("arm_seq"),
        100.0 * (1.0 - G("arm_ring3") / G("arm_seq"))
    );
    println!(
        "  + all 8 extractions (extract)       {:.1} GB/s  = {:.0}% of ring3  [extraction costs {:.0}%]",
        G("arm_extract"),
        100.0 * G("arm_extract") / G("arm_ring3"),
        100.0 * (1.0 - G("arm_extract") / G("arm_ring3"))
    );
    println!(
        "  + the 8 decodes (decode)            {:.1} GB/s  = {:.0}% of extract [decode costs {:.0}%]",
        G("arm_decode"),
        100.0 * G("arm_decode") / G("arm_extract"),
        100.0 * (1.0 - G("arm_decode") / G("arm_extract"))
    );
    println!(
        "  decode end-to-end vs coalesced      {:.0}% of seq  ({:.1} -> {:.1} GB/s)",
        100.0 * G("arm_decode") / G("arm_seq"),
        G("arm_seq"),
        G("arm_decode")
    );
    println!(
        "  SAME mapping, 4-deep unroll (BIT-EXACT) {:.1} GB/s = {:.3}x decode",
        G("arm_decode_u4"),
        G("arm_decode_u4") / G("arm_decode")
    );
    println!(
        "  half2 accumulator (NOT bit-exact)       {:.1} GB/s = {:.3}x decode  [dead]",
        G("arm_decode_h2"),
        G("arm_decode_h2") / G("arm_decode")
    );
    println!("  loop ILP (tiles per lane per iteration), NOT the same mapping:");
    for tpi in [1usize, 2, 4, 8] {
        let name = format!(
            "arm_decode{}",
            if tpi == 1 {
                String::new()
            } else {
                tpi.to_string()
            }
        );
        println!(
            "    tpi={tpi}  {:>7.1} GB/s   = {:.3}x  vs tpi=1",
            G(&name),
            G(&name) / G("arm_decode")
        );
    }
    let _ = G("arm_ring1");

    // ---------------------------------------------------------------- T15 ---
    // The question, as a measurement: does changing WHICH BYTES each lane asks
    // for lift the read rate, at the shipping ALU, the shipping lane->code map
    // and the shipping accumulation order?
    println!();
    println!("  T15 — which bytes does each lane ask for? (shipping ALU, bit-exact checked)");
    println!(
        "    {:<14} {:>8} {:>9} {:>10}   {}",
        "arm", "GB/s", "x/shift", "x/q32_8x", "what the fetch is"
    );
    let t15 = [
        (
            "arm_ring1",
            "ring map, 1 load/tile, 1 in flight (T3 baseline)",
        ),
        ("arm_ring1_8x", "ring map, 1 load/tile, 8 in flight"),
        (
            "arm_x32_shift",
            "shipping window, 2 direct loads/tile, 1 in flight",
        ),
        (
            "arm_x32_8x",
            "shipping window, 2 direct loads/tile, 8 in flight",
        ),
        (
            "arm_seq96_1x",
            "96 B tile, 24 words in lane order, 1 in flight",
        ),
        (
            "arm_seq96_8x",
            "96 B tile, 24 words in lane order, 8 in flight",
        ),
        (
            "arm_q32_1x",
            "SHIPPING map 1 load + 1 quad shuffle (32 req)",
        ),
        (
            "arm_q32_s2",
            "shipping map, 2 warp shuffles (prices the shuffle)",
        ),
        ("arm_q32_8x", "shipping map, 8 in flight"),
        ("arm_q24_1x", "REQUEST FLOOR 24 loads + 2 warp shuffles"),
        ("arm_q24_8x", "request floor, 8 in flight"),
        ("arm_qrot_1x", "shipping map on the ROTATED copy (repack)"),
        ("arm_qrot_8x", "rotated copy, 8 in flight"),
    ];
    for (name, what) in t15 {
        println!(
            "    {name:<14} {:>8.1} {:>9.3} {:>10.3}   {what}",
            G(name),
            G(name) / G("arm_x32_shift"),
            G(name) / G("arm_q32_8x")
        );
    }
    println!(
        "    REQUEST FLOOR (96 B tile, no byte moved): {:.1} GB/s vs defect map at 8-in-flight {:.1} ({:+.1}%)",
        G("arm_q24_8x"),
        G("arm_q32_8x"),
        100.0 * (G("arm_q24_8x") / G("arm_q32_8x") - 1.0)
    );
    println!(
        "    REPACK (6-word rotation of every 96 B tile): {:.1} vs {:.1} at 8-in-flight ({:+.1}%)",
        G("arm_qrot_8x"),
        G("arm_q32_8x"),
        100.0 * (G("arm_qrot_8x") / G("arm_q32_8x") - 1.0)
    );
    // The 5 % gate, read at MATCHED ILP -- the only comparison that isolates
    // "which bytes each lane asks for". At 1 load in flight the shipping fetch is
    // `arm_q32_1x` (1 load + 1 quad shuffle); at 8 it is `arm_q32_8x`.
    // `arm_x32_shift`/`arm_x32_8x` are that window with BOTH words loaded directly
    // (no shuffle) and are a *map* variant too, not the shipping fetch: comparing
    // a candidate against the 1-deep reference while the candidate runs 8-deep
    // prices the loop shape (T10's rejected axis) and once printed "PORT IT" for
    // `arm_q32_8x` -- the *unchanged* shipping map. Do not rank across ILP.
    println!(
        "    matched-ILP gate: 5% = {:.1} GB/s over arm_q32_1x, {:.1} over arm_q32_8x",
        1.05 * G("arm_q32_1x"),
        1.05 * G("arm_q32_8x")
    );
    let mut best_matched: (&str, f64, f64) = ("", 0.0, 0.0);
    // `true` = the arm produces the SHIPPING VALUES (both window words, shipping
    // window + decode; every one of them is in an identity-checked pair in the
    // `[check]` block above). `false` = a request/code-rate diagnostic that does
    // NOT pay the cost of delivering the second word or of decoding it
    // (`arm_ring1`/`arm_seq96_*`), so its ratio is an upper bound, never a
    // candidate. Only the `true` rows may clear the gate.
    for (ship, cands) in [
        (
            "arm_q32_1x",
            [
                ("arm_x32_shift", true),
                ("arm_qrot_1x", true),
                ("arm_q24_1x", true),
                ("arm_ring1", false),
                ("arm_seq96_1x", false),
            ],
        ),
        (
            "arm_q32_8x",
            [
                ("arm_x32_8x", true),
                ("arm_qrot_8x", true),
                ("arm_q24_8x", true),
                ("arm_ring1_8x", false),
                ("arm_seq96_8x", false),
            ],
        ),
    ] {
        for (c, value_ok) in cands {
            let r = G(c) / G(ship) - 1.0;
            let note = if value_ok {
                ""
            } else {
                "  [diagnostic: no decode / no second word, redistribution unpaid]"
            };
            println!(
                "      {c:<14} vs {ship:<11} {:>7.1} vs {:>7.1} GB/s = {:+.1}%{note}",
                G(c),
                G(ship),
                100.0 * r
            );
            if value_ok && r > best_matched.2 {
                best_matched = (c, G(c), r);
            }
        }
    }
    println!(
        "    ILP 8 vs ILP 1, SAME map (this is the T10 axis): x32 {:.1} -> {:.1} ({:+.1}%)  q32 {:.1} -> {:.1} ({:+.1}%)  ring1 {:.1} -> {:.1} ({:+.1}%)",
        G("arm_x32_shift"),
        G("arm_x32_8x"),
        100.0 * (G("arm_x32_8x") / G("arm_x32_shift") - 1.0),
        G("arm_q32_1x"),
        G("arm_q32_8x"),
        100.0 * (G("arm_q32_8x") / G("arm_q32_1x") - 1.0),
        G("arm_ring1"),
        G("arm_ring1_8x"),
        100.0 * (G("arm_ring1_8x") / G("arm_ring1") - 1.0)
    );
    println!("    best matched-ILP candidate: {best_matched:?}");
    if best_matched.2 >= 0.05 {
        println!(
            "    VERDICT: a value-preserving map change clears 5% at MATCHED ILP -- port it and measure production."
        );
    } else {
        println!(
            "    VERDICT: NO value-preserving map change clears 5% at matched ILP; every cross-ILP winner is the T10 (rejected) axis, not a layout win."
        );
    }

    // ------------------------------------------------------------ part 2 ---
    println!();
    println!("part 2 — ALU issue ceiling vs chain count (ILP sweep), medians of 5");
    let threads = GROUPS * TPT;
    let buf = device.new_buffer(threads * 4, MTLResourceOptions::StorageModeShared);
    let itersbuf = device.new_buffer(4, MTLResourceOptions::StorageModeShared);
    unsafe {
        *(itersbuf.contents() as *mut u32) = ITERS;
    }
    let mut res: Vec<(String, f64)> = Vec::new();
    let mut p2_states: Vec<(&str, metal::ComputePipelineState)> = Vec::new();
    let mut p2_times: Vec<Vec<f64>> = Vec::new();
    for name in [
        "p2_int4", "p2_int8", "p2_int16", "p2_int32", "p2_fp4", "p2_fp8", "p2_fp16", "p2_fp32",
        "p2_mix16", "p2_mix32", "p2_mul16", "p2_mul32", "p2_add16", "p2_ax16",
    ] {
        let f = lib
            .get_function(name, None)
            .unwrap_or_else(|_| panic!("{name} missing; have {:?}", lib.function_names()));
        p2_states.push((
            name,
            device.new_compute_pipeline_state_with_function(&f).unwrap(),
        ));
        p2_times.push(Vec::new());
    }
    for _round in 0..7 {
        for k in 0..p2_states.len() {
            let st2 = &p2_states[k].1;
            let cb = queue.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(st2);
            e.set_buffer(0, Some(&buf), 0);
            e.set_buffer(1, Some(&itersbuf), 0);
            e.dispatch_thread_groups(MTLSize::new(GROUPS, 1, 1), MTLSize::new(TPT, 1, 1));
            e.end_encoding();
            let t = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            p2_times[k].push(t.elapsed().as_secs_f64());
        }
    }
    for (k, (name, _)) in p2_states.iter().enumerate() {
        let name: &str = name;
        let times = &mut p2_times[k];
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = times[times.len() / 2];
        // Warp-instructions per second: one issued instruction moves 32 lanes.
        // Chains are independent, so the instruction count is the patch length.
        let chains: f64 = match name {
            "p2_int4" | "p2_fp4" => 4.0,
            "p2_int8" | "p2_fp8" => 8.0,
            "p2_int16" | "p2_fp16" | "p2_mix16" => 16.0,
            "p2_mul16" | "p2_add16" | "p2_ax16" => 16.0,
            _ => 32.0,
        };
        let instrs_per_iter = match name {
            // T2: 3 ops per chain now -- mul, lop3 (the xor+and), and the xor that joins
            // the two independent operands. The old `* 2.0` under-counted the
            // repaired body, which would silently inflate every int rate by 50%.
            "p2_int4" | "p2_int8" | "p2_int16" | "p2_int32" => chains * 3.0,
            // One op per chain per iteration; `p2_ax16` is the and+xor pair,
            // counted as two. If the compiler folds them into one LOP3 the
            // reported rate halves and that is the diagnostic, not a bug.
            "p2_mul16" | "p2_mul32" | "p2_add16" => chains * 1.0,
            "p2_ax16" => chains * 2.0,
            "p2_fp4" | "p2_fp8" | "p2_fp16" | "p2_fp32" => chains * 2.0, // 2 fma
            "p2_mix16" => 16.0 * 2.0 + 16.0 * 2.0,
            _ => 32.0 * 4.0,
        };
        let warps = threads / 32;
        let rate = instrs_per_iter * ITERS as f64 * warps as f64 / m / 1e9;
        res.push((name.to_string(), rate));
        println!(
            "  {name:<10} {:.3} ms   {:.1} G warp-instr/s   [{:.3}-{:.3}]",
            m * 1e3,
            rate,
            times[0] * 1e3,
            times[times.len() - 1] * 1e3
        );
    }
    println!();
    let get = |n: &str| res.iter().find(|(k, _)| k == n).map(|(_, v)| *v).unwrap();
    println!(
        "  int plateau 16 chains {:.1} G warp-instr/s   fp plateau 16 chains {:.1} G",
        get("p2_int16"),
        get("p2_fp16")
    );
    // T2 sanity gate. The repaired integer arms must be LINEAR in chain count:
    // issue capability means doubling independent chains roughly doubles the
    // rate. If `p2_int` still scales n^2, the dependency is back and no integer
    // ceiling from this file may be quoted (AGENTS.md §3.4: an instrument that
    // cannot fail is not a measurement).
    {
        let (r4, r8, r16, r32) = (
            get("p2_int4"),
            get("p2_int8"),
            get("p2_int16"),
            get("p2_int32"),
        );
        println!(
            "  int linearity: 4->8 {:.2}x  8->16 {:.2}x  16->32 {:.2}x  (all ~1.00x if issue-bound; \
             the broken generator gave 0.25x)",
            r8 / r4,
            r16 / r8,
            r32 / r16
        );
        if r16 / r8 < 0.7 {
            println!(
                "  VERDICT: integer arms still super-linear -- the p2_int dependency \
                 is NOT fixed; ignore every integer number above."
            );
        } else {
            println!("  VERDICT: integer arms linear -- the int ceiling below is usable.");
        }
    }
    println!(
        "  mixed(16+16) {:.1} G vs max(int16, fp16) {:.1} G -> {:.2}x  (>1 => the int and fp pipes overlap)",
        get("p2_mix16"),
        get("p2_int16").max(get("p2_fp16")),
        get("p2_mix16") / get("p2_int16").max(get("p2_fp16"))
    );
    println!(
        "  if one shared port, mixed(16+16) would be ~int16+fp16 = {:.1} G; measured {:.1} G",
        get("p2_int16") + get("p2_fp16"),
        get("p2_mix16")
    );
}

fn set_p1(buf: &metal::Buffer, tiles: u32, groups: u32, words: u32, stride: u32) {
    unsafe {
        let p = buf.contents() as *mut u32;
        std::ptr::write(p, tiles);
        std::ptr::write(p.add(1), groups);
        std::ptr::write(p.add(2), words);
        std::ptr::write(p.add(3), stride);
    }
}
