# plan
- V1 harness: spec/splash-ssd-fill-gaps/bench/{ssd_run.py,abab.py} (take the disk lock themselves; never wrap in lockf);
  binary ~/.kaplumba/bin/stack/splash. For fixed3 either patch a copy of serve_options.py outside the repo or run the binary
  directly. Read spec/ideas-25tps/30-verify-rows-sweep and 29-cycle-reconcile notes first (tau = CYC committed per cycle).
- V2 sources: spec/splash-ssd-fill-gaps/evidence/t2-base trace, ideas-25tps/29 cycles tsv, splash-expert-cache-predictor-99 evidence.
