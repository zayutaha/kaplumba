# Implementation notes

- Logs show the existing attach warmup taking approximately 1.1 seconds to its first token and another image request taking approximately 1.0 seconds; the engine status also showed two encodes, zero embedding reuses, and one eviction. These were observed requests, not a controlled benchmark or proof that the two requests contained identical images.
- Studio gates Send on the entire 8-token warmup. PDF attachments first go through /apply-template for a rendered cover. The lower PDF renderer already locks and rechecks its cache before rendering; the higher Studio cache still calls into it on a hit, repeating decode, hashing and accounting.
- Tracked Studio HTML and live Studio HTML differ in one inline-math CSS line. Preserve it with a targeted patch when deploying.
