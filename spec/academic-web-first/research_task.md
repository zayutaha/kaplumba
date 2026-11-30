# Research worker task

Complete requirement R7 and support R8 in `spec/academic-web-first/spec.md`. Follow the specification and report implementation notes in `research-agent-notes.md`. Do not edit product code.

Collect a stratified sample of at least 60 publicly accessible question-and-answer pages across at least 10 independent sites, including school and college levels and at least five subject families. Include Shaalaa and a varied set of other education/solution sites. Seek a mix of mathematics, physics/other sciences, humanities/social sciences, language, and computing/business where available. Record the source URL, site, level, subject, whether the question and complete answer/steps fit in the first N-token prefix, and the exact token count through the end of the complete answer/steps. Never save or quote full solution text in evidence.

Use the current Inkling tokenizer for counts. The live backend already has Inkling loaded; query its tokenizer endpoint if that is the reliable exact interface, or use tokenizer files offline. Do not start, load, or benchmark any model and do not issue completions. Do not stop/restart Studio or modify any live files. Keep network access to public pages only; do not bypass paywalls, logins, or bot checks.

Provide:

- `evidence/page-sample.csv`: one row per page with URL, site, school/college level, subject family, exact prefix token count for complete answer/steps, and inclusion/quality notes.
- `evidence/page-budget-report.md`: sample selection method, sites and counts, coverage by token thresholds (at minimum 500, 750, 1,000, 1,250, 1,500, 2,000), overall/site/level/subject distributions, and a recommended smallest N that meets R8. Include limitations and inaccessible sources.
- `research-agent-notes.md`: tokenizer interface used, exact commands, measurement gotchas, and any deviations.

Do not change the thresholds in the specification. If the sample cannot reach them, report the observed coverage and explain why; do not inflate or fabricate the sample.
