# Implementation notes

- Confirmed scope with the user: same model and benchmark settings, isolated expert-store research allowed, 8 decimal GB across the active stack including file-cached weights, subtract KV only.
- Existing service on localhost port 9321 had one native engine process during preflight. Studio listener on port 18821. No inference request or change was made.
- Prior measured sampled decode 54.3–62.6 tok/s and cold prefill approximately 588–624 tok/s. Prior ready process sum 13.84 GB is from an earlier build, and excludes extra file-cache attribution. Existing 6–7 GiB fixed arena tests reduced speed. Mapped images reduced process accounting, while lower live expert admission and slow inference failed the service screen.
