# 14 idle-turn-prefetch — use the seconds while the user is typing
## Goal
After a reply the SSD is idle while the user reads and types. The next reply reuses this conversation's parts, but
prefill of the new message evicts many of them. Reload the conversation's hottest parts during the idle gap and keep
them through prefill, so the reply's first hundred words don't stall. Target: +10% on the first 200 tokens of each
turn (multi-turn is the goal metric). Modest but free and exact.
## Restrictions
Exact; no memory increase (same cache); must stop instantly when a request arrives.
## Requirements
R1 Idle-time reload of top-frequency parts. R2 Pinning through prefill. R3 Scripted 3-turn ABAB x3.
## Acceptance
First-200-token tg/s ≥+8% on turns 2–3, no loss elsewhere; committed.
