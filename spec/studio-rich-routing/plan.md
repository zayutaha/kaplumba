# Plan

Studio exposes guidance and tool schemas from studio_tools.py. The model sees guidance before deciding whether to read skills/rich-answers/SKILL.md. Update the guidance, discovery wording and component schema description together in the maintained copy under spec/studio-rich-components/work. Align the two prompt reference files with the shipped text.

The browser also appends a control policy when search or code tools are off. Replace its competing recommendation with a statement of availability so the system guidance decides when to use a component.

T1 covers requirements 1 and 2. Use Luna in a separate worktree. T2 covers requirement 3. Check the effective prompt and scope the model smoke to a few sequential requests against one model process. Record the exact distinction between configuration, fixture checks, and sampled behavior. Review the actual live gateway source and restart mechanism before applying the reviewed patch, with a backup for rollback.

The follow-up reuses charts for all data displays, adds structured-guides and diagrams, and retires the catchall. The fixed model prompt maps the user goal to a specific skill ID. Keep the current schemas and renderer. Check skill discovery and valid renderer calls through a candidate gateway on the existing backend before production rollout.
