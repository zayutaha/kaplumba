Read `spec/inkling-sampled-profile/spec.md` first and complete its T1 audit. The spec is the instruction source.

Inspect only the local engine source and tests. Return exact switches and entry gates for (a) ordinary sampled multi-token decode attribution, (b) coarse sampled decode timeline, (c) per-kernel decode attribution, and (d) cold prefill GPU profile. Explain the overhead or limitations of each, especially command-buffer waits and any setting that needs to be paired with another env variable. Explain how to verify that the profile came from the intended chat request and not an unrelated forward. Cite every finding with file and line. Write the report to `spec/inkling-sampled-profile/t1_profile_audit.md`.

Do not run a model, contact the live service, build, run tests, edit product source, or change git state. End with the exact recommendation for T2 and any profile mode that should be avoided for tok/s measurements.
