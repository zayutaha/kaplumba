T1 → 1. Install Markdown in stack-s93/root/server/skills and validate metadata.
T2 → 2. Extend existing studio_tools.py fetch output via installer, test cached fixtures.
T3 → 3. Snapshot metadata and content versions in Studio, reorder Inkling template, validate after manager restart. Back up runtime before edits. Cache eviction and history trimming may require reloading.
T3 also covers 4. Split merged leading system at catalog heading in managed template.
T4 → 5. Update Studio prompt and turn guidance via context.cjs. Replay ambiguous document requests and chat controls.
T5 → 6. Align Studio system, tool, turn and result instructions via clarify.cjs. Exercise unclear target, clear topic and simulated incomplete result with managed model.
T6 → 7. Replace preview-only dispatch. Respect explicit part and offsets, bound combined page text before history slicing, release failed URL keys.
T7 → 8. Studio JS uses zero-width gateway range probes with bounded concurrency/time and the gateway page cache. Enforce chars in schema and dispatcher, use exact gateway ranges.
T8 → 9. Update guidance and verify a managed model tool selection.
