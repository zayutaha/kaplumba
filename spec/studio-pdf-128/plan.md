# Plan

Studio sends inline PDF parts to the gateway. The PDF worker caps its page count using documents.MAX_PAGES, which derives from protocol.MAX_IMAGE_SPANS. The API prepares image spans using its own installation of the Python protocol. The native engine validates the count with ProtocolLimits.maxImageSpans. Raise the count at both source definitions and mirror Python into both installations. Archive the external source patch. Leave the wire layout, scaling, worker quotas and context guard in place.

T1 aligns the source limits and checks the protocol boundary in a detached worktree with its own build directory. Use the installed Metal libraries. T2 checks single and combined uploads and a page-128 recall prompt from Studio. Stop the old model before starting the candidate, then prove live health and retain rollback files.
