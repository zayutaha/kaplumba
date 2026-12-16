# Plan
Levers, in order of cost (cheapest first). Each is measured before the next.

L1 (R1, R2): baseline at 32k on the current build, lanes=2 as Studio runs it. Footprint, TTFT, decode, prefill. Breakdown by vmmap/heap if available.
L2 (R3): same run with lanes=1. Lane 2 may hold reserved KV or arena memory that a single user never needs. No quality or speed cost expected for one chat.
L3 (R4): allocator slack. The idle snapshot shows allocated 2.30 GB with 627 cache pages; the pool rounds to fixed pages and aligned extents. Compare bytes used vs bytes allocated at 32k.
L4 (R5): disk-backed older local-window pages. Codex's spec/inkling-active-kv-lossless patch (disk-window-screen.patch, uncommitted in /private/tmp/imt-prefill-wt) plus its open T5/T6 tasks. Ceiling ~290-320 MiB at 32k; restricted to pages decode never reads.
L5: decode-time scratch and prefill arena release, from Codex's spec/inkling-memory-trim T11 (30 s idle timer). Must not free anything during a reply.

Dependencies: L2 and L3 need only Studio stopped and one engine run each. L4 needs T6 gates. L5 is off until L1-L4 show the remaining gap.

Measurement harness: scripts go under this spec folder. Runs go through the serial engine lock. Do not run two model processes.

Risks:
- Stopping the live Studio backend interrupts the user's chat. Needs explicit approval (see tasks.md T1).
- If L1-L4 cannot reach 1 GiB, the goal cannot be met under these restrictions. The report will say so with numbers.
