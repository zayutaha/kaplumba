# Tasks

- [x] T1: Studio HTML send and attachment flow (`701c0cda`). Composer cases pass. Restoring the preparation gate on a scratch copy failed both image and PDF tests with “Send is blocked by unfinished preparation.”
- [x] T2: Coalesced identical image/PDF warmups in the same chat (`4c1e3343`). Six tests cover reuse, changed payloads, retries, expiry, navigation, and send handoff. Bypassing the comparison made both identical-warmup tests fail.
- [x] T3: Firefox delayed-preflight and real gateway checks for images and PDFs, then deployed to all three Studio gateway ports. Timings and rollback are in implementation notes.
