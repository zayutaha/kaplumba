# Tasks

- [ ] T1 — Generate exact 8,189/16,379 token streams using `/apply-template`, then use Splash `decode-profile` to attribute per-dispatch GPU time. Preserve exact model/settings and memory evidence, restore original backend, and summarize the dominant measured kernels. Files: `spec/inkling-prefill-profile/evidence/*`; validate request statuses, exact build identity, profile events, and restored Studio HTTP response.
