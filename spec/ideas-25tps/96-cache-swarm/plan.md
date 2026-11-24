# plan
swarm.py (research tooling) launches lead waves per theme round-robin, max 20 concurrent, 25-min cap, memory gate, backoff on fast failures, board refresh 60 s, watchdog 15 s. Themes: see swarm.py THEMES. Coordinator checks the board periodically, re-verifies top entries, then writes the engine spec.
