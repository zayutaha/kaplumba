# T6 dev engine
Private copy: ~/.kaplumba/jobs/qwen38-30tps/continuation/eng/src (rsync of ~/.kaplumba/dev/wt-rebuild @6c0c26f, no build dirs).
Build: cd …/eng/src && make -j10 build/splash   (system xcrun metal 32023.922; ~38 s cold).
t6a-dev.patch = diff vs wt-rebuild: SPLASH_TRACE_PIPELINES pipeline timing log; SPLASH_NATIVE_START_TIMEOUT server override.
Launch: wrappers/dev.sh (splash-chat s110 knob set) via bench/devprobe.sh or sc117_bench.py --python wrappers/dev.sh.
Required: SC117_EXTRA="SPLASH_DRAFT_CODEBOOK_INT8=0" (reconstruction has no draft_select_edges_i8 kernel).
