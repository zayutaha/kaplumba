# Tasks

- [x] T1 — Generated exact 8,189/16,379 token streams through `/apply-template`; Splash `decode-profile` completed both one-cycle traces with per-dispatch attribution. M32 MoE gate/up + down accounted for 55.6%/53.4% of prefill GPU time. Preserved ordinary baseline request records, profiler logs, model/settings, and footprint; restored original backend and verified Studio HTTP 200. Report: `profile_report.md`. No engine/kernel/model change was made.
