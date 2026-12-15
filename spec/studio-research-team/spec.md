# Studio Deep Search team

## Goal
Give a saved Studio chat a deliberate, user-directed research workflow. A planner learns how to investigate the actual question, negotiates scope, then coordinates independent investigations on one local model and produces a verifiable, comprehensive answer tailored to the decision or topic.

## Non-goals and restrictions
Preserve existing automatic research, search permissions, quick answers, attachments, prompt settings, other tabs and normal chat timing. No domain templates, fixed research roles, padding, new hardware, external inference, Python product code, extra model loads, cache purges or manager changes. Use the approved existing Studio Q8 exception to AGENTS §8 only for this mode. No precision downgrade or disabling the memory guard. Keep the existing single-user limits. Target research completeness and memory safety. No speedup claim.

## Requirements
1. Cmd Shift D and an accessible visible toggle arm/disarm only the next successfully submitted request. Show armed state. Require enabled web, saved chat, active Splash Q8 and permissions. Explain blockers without losing the draft. Never silently switch settings.
2. Seven logical agents total. Original planner and six independently scoped researchers, each with a 65,536 token window including inputs, tool text and generation. One shared model. Keep two research slots busy when available, refill independently, never exceed two. Planner runs separately before and after. Verify overlap and capacity first.
3. Before interviewing, search for and read guidance on investigating this specific question. Display a sourced methods guide plus tentative plan. Ask focused follow-up rounds driven by unknowns, conflicting requirements and evidence. Allow skips, corrections, cancellation and explicit assumptions.
4. Present revised scope, assumptions, criteria, six distinct assignments, expected effort and stopping conditions. Only explicit approval of the current version starts researchers. Revisions invalidate approval.
5. Each worker searches, reads, pursues missing evidence and checks contradictions. Preserve detailed individual reports with traceable linked citations, confidence, limitations and unresolved disagreements. Continue to sufficiency or stall. Offer extension at budget or progress limits.
6. Original planner reconciles all six, rechecks decisive conflicts and produces a detailed cited report or comparison chosen for the question. Keep all reports available and export as Markdown.
7. Show progress and stop, checkpoint locally per saved chat, manually resume after interruption. Bound retries, permit user-approved labelled partial synthesis only after failures. Do not persist secrets or expose one chat's work to another.
8. Preserve live Studio customizations. Deploy only verified changes to the active page with rollback and drift detection.

## Acceptance
Prove actual paired model execution and 64K accounting, test scheduling, permissions, approval invalidation, isolation, recovery, source fidelity, overflow, export and existing interactions. Exercise an open topic and a decision with different assignments end to end, including real Studio and browser verification where available. Record failures and mutations. No promotion after a failed gate.

## Open questions
None. Latest one lead plus six researchers and two-at-once request supersedes four simultaneous workers and 128K planner.

## Continuation approved after T1
Continue through diagnosis, implementation and verification despite the failed cold-prompt trial. Preserve two concurrent workers with separate real 64K Q8 windows. Measure model overlap independently from HTTP concurrency. Preserve cold-test result. Do not claim simultaneous full prompt processing based on queue depth. No waiting for unrelated GUI changes.

## Review clarifications for R1, R5, R6
Use Deep Search as visible name. A worker cannot finish successfully without reading supporting evidence. Every factual finding must have an agent-owned source, with unavailable material and gaps distinguished. Retain long-form detail beyond a single JSON answer. Show and export all report details. Preserve evidence when generation hits a limit.
