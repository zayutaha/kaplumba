# Implementation notes

Live preflight rejected a synthetic 65-page PDF at the 64-page render limit. Studio gateway and API are separate Python installations, and the engine has an additional native limit. The 128-page scope is the existing shared page budget extended, subject to the existing size and context guards.

T1 starts from Splash 3becb28e7cdaa806ecf5732b88b302e7a2418034. The existing build at /private/tmp/imt-prefill-build/splash was byte-identical to the installed binary and reported src-74ba118e1914be5fefac2e84a845b95f1d479b14b240ffe55bcc6c483718947b. Detached worktree and separate build reused its exact two Metal libraries. The new native build reports src-d9d5be5f4da524730ec718e4996cea6481852c51960a7c97e78e9e4e867dc514.

Native protocol test first failed against the old limit with image span count exceeds its limit. After changing the bound, 128 spans round-tripped and 129 was rejected. The full native protocol fixture, device-check and 35 Python wire tests passed. The Python document and image suites could not import the optional OpenAI test client in the Studio venv. The gateway expansion check used real PDFium rendering and covered 65, 128, cached 128, 129, 64+64 and 64+65. Every accepted page produced a separate ordered image.
