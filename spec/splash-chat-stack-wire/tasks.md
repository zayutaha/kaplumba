# tasks
- [x] T1 backup + copy engine to bin/stack (bin/splash-chat.bak-stack; bin/stack/{splash,splash.config,splash.metallib,host-step.metallib}+configs, copied from wt-stack/build, cmp-identical)
- [x] T2 edit ROOT/BIN/env (ROOT=dev/wt-stack, BIN=bin/stack/splash, +SPLASH_LOOKAHEAD_PARTIAL/REUSE_DOWN; MODEL_DIR kept)
- [x] T3 A1/A2 check (piped run: engine ready 32s, reply 10.8 tok/s greedy, 2 [lookahead] log lines, no errors; engine stopped, no model process left)
