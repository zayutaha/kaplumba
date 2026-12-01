# Plan

## Data flow (Splash engine, source: ~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src)
KV pool pages of 32 tokens. Full page = 6 MiB (global + local layers K/V), Slim = 1 MiB (global only). Local layers need only the last windowPages=32 pages; older pages may be trimmed Full->Slim when no reader/state tail pins them (KvCache::orders trimmable, tailFull). Studio runs `--max-concurrent-requests 2 --kv-format bf16 --max-context 65536 --max-cache-disk 4G`.
Prior evidence: 64 extra full pages (320 MiB) live at 32k, all with exact disk copies; T5 standalone restore of a 160 MiB window ~31 ms.

## Work split (disjoint files)
- Job A (agy, worktree ~/.kaplumba/work/kvhalf-a, branch kvhalf-a, owns runtime/engine/Cache.cpp, KvCache.cpp/.hpp, RuntimeResources.mm and their tests): R4. Build with own build dir ~/.kaplumba/work/kvhalf-a-build. Unit tests (engine-tests) incl. sabotage. No model loading.
- Job B (agy, worktree ~/.kaplumba/work/kvhalf-b, read-only on source): R2 byte budget from source, R3 feasibility, R5 ranking. Writes only kvhalf-b/research.md. No model loading, no builds needed.
- Coordinator: R1 baseline, all model measurements (stops/restarts Studio), R6 A/B, commits.

## Sequencing
T1 baseline (coordinator) || T2 job A || T3 job B -> T4 A/B of candidate A -> T5 decide next candidate from research.md -> T6+ build/measure until >= 50% or infeasibility proven.

## Risks
- Patch needs lanes=1; Studio uses 2. If lane 2 matters, A must be made 2-lane-safe.
- 50% requires shrinking global K/V (~1 GiB at 32k), which decode reads every token. Lossless codecs measured 16-21% smaller and 2x slower per tile; SSD streaming of 1 GiB/token is impossible at decode speed. Infeasibility is a real outcome.

## Requirement -> tasks
R1 T1; R2/R3 T3; R4 T2,T4; R5 T5+; R6 T4,T6.
