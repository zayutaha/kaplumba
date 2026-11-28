Read `WORKER-RULES.md`, `spec/inkling-performance-100tps/spec.md`, `plan.md`, and `tasks.md`. Complete T1 only. Write `spec/inkling-performance-100tps/survey_report.md`. Do not edit product code, stage, or commit.

Survey this repository's measured performance work before proposing anything: inspect `spec/ideas-25tps/` and relevant later decode/prefill specs, including their negative results, exactness gates, memory results, and whether each result applies to the currently served `local/inkling-2-mini` Splash configuration. Read source paths only as needed to confirm current paths. The user explicitly forbids quality loss and memory growth; all candidates must keep exact weights and KV and the 8 GiB expert-memory cap. No extra hardware, cloud, llama.cpp, or second model.

Do not start or load a model, make requests to ports 9321/18821, run GPU jobs, or benchmark. Read-only inspection only. Do not edit outside the report. In the report:
- Record current model/runtime config if available from read-only process metadata, with uncertainty called out.
- Separate measured candidate opportunities for sampled decode vs cold prefill vs cache reuse.
- For each candidate, cite exact `spec/path:line` evidence, expected metric, exactness risk, memory risk, and whether it is still untested or previously killed.
- Prefer the top 3 candidates that have not already been killed; do not inflate projections or treat isolated kernel throughput as chat throughput.
- Recommend a safe task order and live A/B measurement design that respects this Mac's one-model-process limit.

Run `git diff --check` on the report. Finish with a concise summary and status.
