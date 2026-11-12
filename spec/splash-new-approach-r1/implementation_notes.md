# notes
- Offline replay: ruby ~/.kaplumba/scratch/research/agy/r8-scripts/online_policies.rb <ABSOLUTE path to spec/splash-iq3-expert-prefetch-50tps/tools/iq3_slot_cache_replay.rb> <slot-events.jsonl.gz> 1 <cap>. Relative path fails (require_relative).
- Slot unit: ~101 MB (9.375 GB arena / 93 slots).
- QoS: SsdReaders.cpp:523 already USER_INTERACTIVE, so no I/O-throttle lever.
