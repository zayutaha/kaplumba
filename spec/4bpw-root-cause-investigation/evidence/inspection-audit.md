# Checkpoint inspection and trust audit

Date: 2026-10-20. Method: source-path audit only; no full checkpoint scan or
model execution. File and line references are from the main workspace at
`4a791738` plus the two D0 documentation commits.

## Call path and ordering

Normal CLI startup calls `TextModel::load_from_dir` once at
`crates/cli/src/main.rs:104-106`. Server worker startup calls it at
`crates/server/src/worker.rs:441`. The loader acquires the GPU lock, then calls
`inspect_model_dir` at `crates/engine/src/model.rs:4534-4542`. That inspection
finishes before host-memory admission, device creation, mapping, or weight load;
admission begins at `model.rs:4550-4565`.

For 4 bpw column-major metadata, `inspect_model_dir` first calls
`preflight_column_major_manifest` (`crates/engine/src/safetensors.rs:1158-1170`).
That calls `load_and_verify` (`:1217-1231`), which verifies the manifest
sidecar, schema, internal consistency, and a recursively generated inventory
of every regular file below the checkpoint root
(`crates/engine/src/repack_manifest.rs:454-492`). The inventory excludes only
the manifest, digest sidecar, and `.kaplumba-owner`
(`repack_manifest.rs:171-176`). `hash_file` streams each remaining file to
compute its full BLAKE3 digest (`:130-149`). This includes vision and embedding
payload files even when they are not selected for text inference.

After file inventory verification, the loader reads quantization/config/
generation JSON and the safetensors index, selects the text graph, validates
its tensor metadata, checks every selected tensor against manifest records, and
hashes up to eight deterministic tensor payload probes
(`safetensors.rs:1171-1182,1263-1385,1387-1425`). Header parsing reads shard
headers and validates ranges; it does not replace the earlier full file hash.
The manifest inventory hashes are done before admission, so rejected admission
can still incur the full checkpoint read.

The full-file inventory opens files independently from `ShardReader::open`.
The manifest `hash_file` path does not set `F_NOCACHE`; the later shard reader
does so at `crates/engine/src/weights.rs:2128-2138` before its own reads. This
establishes different cache advice on the two paths, not a measured cache
residency or swap effect. No code path in the audited normal CLI or server
startup calls `inspect_model_dir` twice in one model load. Other explicit
callers exist in repacker tooling and tests; they are separate processes or
operations, not evidence of repeated inspection in a normal load.

## Format and tensor trust checks

For a column-major destination, the manifest descriptor must match the
quantization configuration and the source descriptor must be row-major
(`safetensors.rs:1234-1260`). Every selected tensor must have a matching
manifest relationship for destination shard/range/dtype/shape, source shape,
transformation, rate, codebook, and layout (`:1263-1370`). Deterministic
payload probes compare each sampled tensor range's BLAKE3 against its manifest
record (`:1387-1425`). The full destination file inventory independently
compares every file's path, size, and BLAKE3 with the manifest
(`repack_manifest.rs:478-492`).

The source tree is named and described in manifest records, but loading a
repacked checkpoint authenticates the destination files. It does not prove
that the original source files still exist or are unchanged. Nor do the
manifest checks establish numerical equivalence of the transform; that needs
the separate correctness investigation.

Expected rejection conditions found in code include a missing manifest,
sidecar mismatch, unsupported manifest schema, malformed/escaping paths,
symlink or unsupported filesystem entry, destination file identity mismatch,
descriptor mismatch, tensor-record mismatch, invalid probe range, and probe
payload mismatch. Existing unit tests in `repack_manifest.rs:578-703` and
`safetensors.rs:2270-2345` encode several of these failure modes. They were
inspected but not run for this audit; this document makes no test-coverage
claim.

## Independent checkpoint metadata

The verified repack's JSON manifest declares 20,074,492,107 destination bytes
across all files. The text selection contains 60 transformer layers and the
text head; declared text layer trellises total 14,643,363,840 bytes, and the
text head trellis is 1,409,286,144 bytes. The difference includes other
destination payloads, including vision and embedding. These are manifest
declarations previously read as JSON, not freshly authenticated payload
identities in this audit. The prior full-payload verification status remains
false in `evidence/inventory.json`.

## Findings and limits

- A full repack inventory read happens before admission and covers files not
  selected for text inference. Its byte count is a source-derived declared
  total, not a physical-memory or swap measurement.
- The inventory and tensor probes are separate reads. A file may be read once
  in full for inventory and again for selected probes; later mapping/weight
  reads are another path. Actual OS reads, cache hits, and page-ins were not
  measured.
- No trust check was weakened or changed. The audit found no basis to remove
  full-file authentication as a performance fix.
- This audit does not establish duplicated inspection in one normal load,
  memory leakage, corrupted tensor values, or causation for swap or slow decode.
