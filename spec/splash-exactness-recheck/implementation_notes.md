# Implementation notes
- Setup: ~/.kaplumba/splash-runtime (README.md). Server option `--verify-rows` in server/serve_options.py:701 only allows auto|all, and its help says auto "lets those outputs differ from run to run" for MoE (i.e. documented behaviour, budget learned online).
- Native flag: runtime/main.mm:156 `--verify-rows auto|all|fixed1|fixed2|fixed3`; selection in runtime/model/Runtime.cpp:2253-2262.
