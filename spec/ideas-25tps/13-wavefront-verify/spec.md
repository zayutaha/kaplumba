# 13 wavefront-verify — stop checking guesses 3 and 4 the moment guess 2 fails
## Goal
Today the whole 4-guess block marches layer by layer together and we pay all its reads even when guess 2 is wrong
(39% of the time), which makes guesses 3–4 worthless. Let guess 1 race ahead (its dependencies allow it), decide it
early, and abort the rest on rejection, cancelling their reads. Saves most of the 40 MB/token speculative bytes
on failed steps and shortens them. Target ~+10–15%. Hard; simulate first.
## Restrictions
Exact (same math, different order); no memory increase; simulation gate before scheduler work.
## Requirements
R1 Trace simulation with measured acceptance. R2 Per-position progress scheduler with read cancellation. R3 Exactness.
## Acceptance
Sim ≥15% and then ABAB ≥+8%; else written kill with the simulation numbers.
