# Round 2: the multiplier is 1/3 rate — what is the instruction-count floor for this decode?

Follow-up to round 1. The rolling-product recurrence (your rank 1) is dead and here is
the measured reason, then the new question.

## Round 1's premise, now measured (your H2 was right about the multiplier)

Model-free chain arms, 7 interleaved rounds, medians (G warp-instructions/s, 32 lanes):

| ops in the chain (per chain per iteration) | G warp-instr/s |
|---|---:|
| integer add, 1 op | **102.4-102.8** |
| mask+xor pair, 2 ops | **108.5-110.1** |
| multiply, 1 op | **29.8-30.7** |
| multiply, 32 chains (flat) | 30.5-30.6 |
| mul + mask + xor, 3 ops | 90.8-91.4 |

So the integer multiplier is **1/3 the rate of the int ALU** (~30 vs ~105 G warp-instr/s,
i.e. ~0.96 T lane-mul/s vs ~3.3 T lane-int-op/s), and the 3-op arm's 91 G is exactly
the mul-limited prediction: its 16 muls/iteration cost as much pipe time as its 32
bitwise ops. Two consequences: (a) each multiply is worth ~3.4 add/and/xor
instructions in pipe time; (b) your recurrence replaces one 32-bit multiply with
64-bit subtract/shift/add plus two `C*r`-style terms — on a 32-bit ALU that is 6-9
instructions, so it cannot win. **Round 1 rank 1 is rejected on measurement, not
opinion.** Rank 3 (lane-class specialisation) I will test in the product kernel.

## The current kernel's measured instruction budget (my own count, to be checked by you)

The kernel is **issue/pipe-bound**, not DRAM-bound: it runs 199.7-205 GB/s at the real
layer shape where the coalesced DRAM ceiling measures 214 GB/s, and 3 bpw is the only
bit rate below the stream ceiling (4 bpw = 249, 6 bpw = 251 GB/s). At **530 G codes/s**
(3 bits = 0.375 B per code) the per-call budget, where one call consumes **8 codes**:

| per 8-code call | instructions | pipe |
|---|---:|---|
| window build `A_hi/A_lo` from two words | 3-4 | int |
| 6 field extracts `(A_hi >> k) & 0xffff` | 12 (**or 6 if folded to a bitfield extract**) | int |
| 2 cross-boundary fields (shl/shr/or/and each) | 8 | int |
| decode `f * 0xCBAC1FED` | 8 | **mul pipe, 3.4x cost each** |
| decode `0x3b603b60 ^ (x & 0x8fff8fff)` | 16 (2 each: and, xor — measured NOT fused) | int |
| `as_type<half2>` + `h.x + h.y` | 8 | fp |
| `float2()` conversions | 4 | fp |
| dot / fma into 2 accumulators | 8 | fp |
| 2 words loaded | 2 | lsu |

That is **~64 instructions per 8 codes = 8 instructions/code**, of which
int-pipe ≈ 43 (≈ 2.85 T lane-int-ops/s at 530 G codes/s ≈ **86 % of the measured int
ALU rate**), mul ≈ 8 (530 G muls/s ≈ **55 % of the measured mul rate**), fp ≈ 20 (≈ 35 %
of the fp rate). The binding constraint is therefore **total int-pipe instructions**,
and the single largest int term after the multiply is the **field extraction**.

## The questions

1. **Is 8 instructions/code really the floor for this format?** Give the minimum
   instruction sequence that produces, for each of the eight 16-bit windows at 3-bit
   stride, the exact 32-bit value `0x3b603b60 ^ ((f * 0xCBAC1FED) & 0x8fff8fff)`, then
   the exact half2 bitcast and `h.x + h.y` in binary16, then the f32
   `acc += dot(x4, decoded4)` in the shipped order. Count every instruction on a
   32-bit ALU with `mul` at 1/3 rate, `add/and/or/xor/shl/shr/bfe` at full rate, and
   `hadd2`/`cvt`/`fma` at the fp rate. Where does my 64-call budget have fat that is
   removable **without changing any value**?

2. **The two cross-boundary fields.** `((A_hi << 2) | (A_lo >> 30)) & 0xffff` and
   `((A_hi << 5) | (A_lo >> 27)) & 0xffff` cost 4 instructions each. The 64-bit window
   they come from is `A = A_hi | (A_lo << 32)` and the fields are simply `A >> 30` and
   `A >> 27`. Is there a 32-bit-only formulation that gets either field in fewer than
   4 instructions, given that `A_lo = wb << sh0` and `A_hi = (wa << sh0) | (wb >> (32-sh0))`
   with `sh0 ∈ {3,11,19,27}` fixed per lane? A funnel-shift (`shf`) or a pair of
   `bfe`-style extracts would do it, but I cannot verify which instructions Metal
   actually selects, so state what you would write in MSL to make the compiler pick
   the cheap form (e.g. is there a portable spelling that lowers to one instruction?).

3. **Bit-exact placement of work on the *idle* pipes.** int ≈ 86 %, mul ≈ 55 %, fp ≈ 35 %
   of their respective rates. Is there any bit-exact way to move int work onto the fp
   pipe (or to use the fp pipe's spare capacity to shorten the int dependency chain)?
   Note `as_type`, bitcast and the mask/xor are integer ops on the fp bit pattern, and
   the half2 add and the conversions are already on the fp pipe.

4. **The multiply, given it is only 55 % loaded.** 8 multiplies per call at 1/3 rate
   cost the same pipe time as ~27 int instructions. Is there a *shorter* exact
   alternative for `(f * 0xCBAC1FED) & 0x8fff8fff` than one full 32-bit multiply,
   knowing that only bits 0-11 and 16-27 of the product are kept, and that `f` is a
   16-bit value that is itself one of eight overlapping windows of the same bitstream?
   If you propose a partial-product scheme, give the exact carry handling and the
   number of instructions, and I will verify it exhaustively over all 2^16 inputs of `f`
   before it goes anywhere near a kernel.

5. **Anything purely-instruction-level I have not listed** — bearing in mind the hard
   constraints: bit-exact (identical fp32 and identical binary16 results, identical
   accumulation order), no tables/codebooks, no load-pattern or scheduling-of-memory
   changes, no change to weights or the on-disk layout.
