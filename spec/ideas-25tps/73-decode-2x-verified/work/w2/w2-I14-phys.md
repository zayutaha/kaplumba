verdict: KILL

killing fact: The 24.4 tok/s exists ONLY at h=1 (full overlap of the 32.73 ms fixed work behind SSD reads). P0 MEASURED idle is 25.3 ms/cycle with 10.7 ms at the cycle seam (draft/sample/accept — no read in flight), ≤0.9 ms per block elsewhere — FACTS.md:161-162. That bounds h ≤ 25.3/32.73 = 0.77 (and realistically 14.6/32.73 = 0.45); h is explicitly "NOT calibrated" (model/frame.py:7, FACTS.md:136). Granting h=1 is physically impossible because reads cannot span the seam. Even granting h's absolute upper bound 0.77 AND both other optimistic levers (R=6.69 ceiling, f=0.338, x=414) the result is 22.43 tok/s < 24.4 — the target is unreachable without h=1.

recomputed gain (physics angle): frame.py:12-16 wall=(1-h)G+max(hG,io), io=x·tau·(1-f)/R, tok/s=1000·tau/wall; G=32.7255, tau=2.055.
- CLAIM: x=414,tau=2.055→B=850.8 MB/cyc; (1-f)=0.662→563.2 MB physical; /6.69=84.2 ms; h=1→wall=max(32.73,84.2)=84.2→1000·2.055/84.2=24.41 tok/s. Internally correct but requires h=1.
- FACTS.md:142 already gives h=1,R=6.69,−12.4% at f=0.301 → 23.1 tok/s; the extra +1.3 to reach 24.4 comes entirely from f 0.301→0.338 (recomputed: f=0.301→23.11, f=0.338→24.41). So f-rise supplies the last +1.3.
- With h capped at measured 0.77, R=6.69, x=414: f=0.268→20.4, f=0.305→21.4, f=0.338→22.43 tok/s. At realistic h=0.45: 18.5–20.1 tok/s.
- With MEASURED shipped-file rate R=4.25 (FACTS.md:160, 91%-full disk), f=0.268 (P0, below model 0.301), h=0.77: 13.35 tok/s.
- Byte cut itself is fine: x=414 is exactly the −12.4% prefetch saving (calibration.txt:55, GF2-01 MEASURED 58.7 MB/tok). The bytes/token survive; the ms/token (via h and R) do not.

what would prove it offline (if SURVIVES/UNSURE): n/a (KILL). A resurrection needs (a) a phase-tagged slot trace showing decode f rises ≥0.037 with Cached Files flat, and (b) a per-layer issue-timing trace showing reads in flight across ≥70% of the 32.73 ms fixed work; neither exists (w1-L08-inte:97-100 R5 blocker).

notes:
- Internal contradiction: removing the 12.4% unused prefetch (I15 component) removes page-cache warming that feeds f, so it fights the claimed f rise; D30 already showed hit +5 pt with tok/s flat.
- Baseline f is MEASURED 0.268 (FACTS.md:159), not 0.301; claim starts from 0.301 and adds 0.037, so real f would be ~0.305 → h=0.77 case 21.4.
- R=6.69 is a rand2m ceiling at 8/16 threads, 2.2 MB QD4 on a less-full disk (FACTS.md:86,167); shipped file at 91% full measured 4.25 GB/s at conc 6.6 — reaching 6.69 needs I01/I02/I03, not free.
- 1-layer lookahead (shipped) already overlaps reads per block (≤0.9 ms idle/block); the only fillable idle is the 10.7 ms seam, where no reads are issued by construction.
- Dead-list check: prefetch-removal family killed (D30, ideas 05/09/11/14/36/38/39/46 at 25tps numbering — FACTS.md:114); phase-split fd is a new mechanism but inherits those kills' null result.
- Exactness note (not the kill): threading a phase bit into readPiece (ExpertStore.cpp:1871-1874) + A4 gate on timing-based row chooser is a distribution-risk surface, but bytes-to-staging are unchanged.
