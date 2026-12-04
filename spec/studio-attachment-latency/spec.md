# Studio attachment latency

## Goal

Make an attached image or PDF sendable as soon as Studio has read its bytes, and reduce repeated work between attachment preparation and the actual question.

## Restrictions

Keep image bytes, PDF page handling and render scale, model inputs, cache limits, and quality unchanged. Use one live model. Keep known attachment validation and PDF persistence failures visible.

## Requirements

1. Enable Send while image preparation or PDF rendering is in progress. Keep background preparation useful and let the model receive the same attachments and prompt on Send.
2. Prevent duplicate sends and stale sends after switching chats or removing attachments. Preserve unrelated edits and file changes made while a send is being prepared.
3. Avoid repeating PDF decode and page accounting work on a Studio expansion cache hit while charging the same per-request byte and page limits. Keep exact expanded parts and normal error handling.
4. Validate both attachment types through the normal path and measure attachment-to-Send, first response, and reuse. Report cold work separately from cached work.

## Acceptance

An unresolved prep request cannot disable Send. A known attachment error still blocks it. A clicked Send produces one foreground request and preserves the original media. A warm PDF hit returns identical parts and still rejects exceeded limits. Repeated media continues to use existing exact caches. Report any remaining cold processing cost.

## Open questions

None for the initial implementation. The user confirmed both image and PDF scope. "Instant" means immediate Send availability and less time to first token without changing model inputs.
