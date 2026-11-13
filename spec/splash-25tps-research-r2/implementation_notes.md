# implementation notes
- Research-only pass. Read-path grep of crates/ for pread/read_at/F_NOCACHE found nothing relevant; expert reader location still unknown (first step of Approach 1).
- splash-ssd-stall-rootcause/report.md is cited in spec.md but not present in that folder.
- Spec's "perfect-foresight ceiling ~20" does not match the 123 ms step model (zero-wait gives ~31 raw); flagged in report.md caveats.
- Calibration factor 0.81 = 17.7 measured / 21.8 raw (tau 2.68 / 123 ms).
