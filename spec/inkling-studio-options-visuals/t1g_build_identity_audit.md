# T1g — active engine source provenance audit

## Conclusion

**Matching source found:** `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src` deterministically computes the active engine id `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0` when given the production configuration constants recorded by that tree's Makefile. The packaged engine binary embeds the same id. This is a match of the project's declared source-and-build-configuration identity; it is not a byte-for-byte reproducible-build comparison of a newly built executable (no build was run).

The minimum safe next step before performance/cache engine work is to pin this exact source tree and configuration as the implementation base, confirm it has not changed since this audit, and make any later engine change in a separate checkout/build. Before claiming results for the active service, either verify the candidate-built binary's embedded id with the repository's `build_identity.py check` path or relaunch the service from that verified candidate. The live service was not queried or changed for this audit.

## Evidence and identity computation

Build-id implementation: `splash-profile-src/dev/tools/build_identity.py`. It hashes the domain prefix `splash-production-build-identity-v1\0`, sorted named constants, and sorted production input files. Production inputs are regular, non-symlink files under `runtime` with extensions `.c`, `.cc`, `.cpp`, `.h`, `.hpp`, `.m`, `.mm`, plus `runtime/metal/kernels/*.metal`, and the identity script itself. Each record includes kind, path/name length and bytes, and content length and bytes. The final SHA-256 is prefixed with `src-`.

The constants used for the comparison were taken from `splash-profile-src/Makefile` (`BUILD_ID_CONSTANT_ARGS`) and the compiler flags there:

```text
runtime=qwen-hybrid-dflash8
engine_cxxflags=-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4
engine_objcxxflags=-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 -fobjc-arc
engine_linkflags=-framework Foundation -framework Metal -framework IOKit -framework IOSurface
production_metalflags=-std=metal4.0 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4
```

The packaged binary is `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash`; `shasum -a 256` returned:

```text
06c55c7c3b2a615712825e5cc641161b3ad82e66b86217e03c160318b1d08f9b
```

`strings` found the exact target build id embedded in that binary. This agrees with the id reported by `/status` in the task brief. No HTTP request was made.

## Candidate roots and deterministic ids

All candidates below were evaluated with the same constants above using `build_identity.py`'s `build_id(root, constants=...)` function:

| Candidate root | Deterministic id / result |
|---|---|
| `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src` | `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0` — exact match |
| `/Users/zayaantaha/.kaplumba/splash-runtime/server-src-9513de3` | `src-d8d572bf41f3fd9b1cbf2fe9e82427adb48d1567748aaf5a2c7acd4017e0b863` |
| `/Users/zayaantaha/.kaplumba/dev/wt-rebuild` | `src-e4893f8da3e78fc76f920f341d672c9c389d327bd0d82b9e1c28a81378f7b33c` |
| `/Users/zayaantaha/.kaplumba/bin/stack-s93/root` | `src-4d08905f741a4021c9025a58d09c21e80e2bccfdaf720b7c5c11cf9b45942b33` |
| `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26` (packaged root) | No production source tree / identity script to hash; bundle contains the executable and runtime files. |
| `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-source` (additional source-like directory discovered inside the named diagnostic directory) | No `dev/tools/build_identity.py`; it is a partial source snapshot and cannot be evaluated as a complete production input tree. |

Existing generated build identity files found in candidate build directories were not used as proof of source identity: they describe their own earlier build outputs, and their ids differ from the target. A preliminary source-only hash without the production constants is likewise not comparable to the serving id; the deterministic match above includes the recorded constants.

## Packaged-bundle provenance

The packaged service root contains `release.json` with only `{"version":"1.7.3"}`. A bounded search of that root for manifests/build metadata and source archives (`*.tar.gz`, `*.tgz`, `*.zip`) found only `release.json`; no source archive, `build-identity.json`, or `BuildIdentity.hpp` was present there. The bundle therefore supplies the engine binary (which embeds its build id), server/runtime files, and release version metadata, but no source archive or full build manifest linking the binary to a checkout. The source match is established by recomputing the declared deterministic identity from the available candidate tree and its Makefile constants, then matching that id to the binary's embedded id.

## Commands used

Read-only inspection; no model/service process, build, benchmark, or source/install edit was performed.

```sh
# Read identity algorithm and source/build constants
sed -n '1,240p' /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src/dev/tools/build_identity.py
sed -n '220,252p' /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src/Makefile

# Compute the candidate ids (Python imports the identity function; it does not build or write)
python3 - <<'PY'
import importlib.util
from pathlib import Path
p=Path('/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src/dev/tools/build_identity.py')
s=importlib.util.spec_from_file_location('bi',p)
m=importlib.util.module_from_spec(s)
s.loader.exec_module(m)
roots=[
 '/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src',
 '/Users/zayaantaha/.kaplumba/splash-runtime/server-src-9513de3',
 '/Users/zayaantaha/.kaplumba/dev/wt-rebuild',
 '/Users/zayaantaha/.kaplumba/bin/stack-s93/root',
]
c={
 'runtime':'qwen-hybrid-dflash8',
 'engine_cxxflags':'-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4',
 'engine_objcxxflags':'-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 -fobjc-arc',
 'engine_linkflags':'-framework Foundation -framework Metal -framework IOKit -framework IOSurface',
 'production_metalflags':'-std=metal4.0 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4',
}
for root in roots:
 print(root, m.build_id(Path(root), constants=c))
PY

# Inspect packaged metadata/archive candidates and binary identity
find /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26 -maxdepth 3 -type f \( -iname '*manifest*' -o -iname '*build*' -o -iname '*.tar.gz' -o -iname '*.tgz' -o -iname '*.zip' -o -iname '*.json' \) -print
cat /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/release.json
strings /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash | rg '^src-[0-9a-f]{64}$'
shasum -a 256 /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash
```

The Codex CLI Luna run was launched through `cxjob.py` as requested but its launcher exited it early (`worker: exit -15`, `STATUS: WORKER_FAILED`) before producing the report; the coordinator verified the read-only transcript evidence and completed this report. No files outside this requested report were written by the audit.
