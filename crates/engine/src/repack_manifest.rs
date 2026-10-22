//! Versioned integrity manifest for transactionally repacked EXL3 checkpoints.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(target_os = "macos")]
use std::os::fd::AsRawFd;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const MANIFEST_FILE: &str = "kaplumba-repack-manifest.json";
pub const MANIFEST_DIGEST_FILE: &str = "kaplumba-repack-manifest.blake3";
pub const MANIFEST_MAJOR: u16 = 1;
pub const MANIFEST_MINOR: u16 = 0;
const HASH_BUFFER_BYTES: usize = 8 * 1024 * 1024;
const VERIFICATION_CACHE_VERSION: u32 = 1;
static NEXT_CACHE_TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FileIdentity {
    pub path: String,
    pub size_bytes: u64,
    pub blake3: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FormatDescriptor {
    pub bits: u8,
    pub codebook: String,
    pub layout: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorRelationship {
    pub name: String,
    pub source_shard: String,
    pub destination_shard: String,
    pub source_start: u64,
    pub destination_start: u64,
    pub byte_len: u64,
    pub dtype: String,
    pub source_shape: Vec<usize>,
    pub destination_shape: Vec<usize>,
    pub source_blake3: String,
    pub destination_blake3: String,
    pub transformation: String,
    pub rate: Option<u8>,
    pub codebook: Option<String>,
    pub layout: Option<String>,
    pub class: String,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorTotals {
    pub tensors: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RepackManifest {
    pub schema_major: u16,
    pub schema_minor: u16,
    pub repacker_name: String,
    pub repacker_version: String,
    pub source_format: FormatDescriptor,
    pub destination_format: FormatDescriptor,
    pub source_files: Vec<FileIdentity>,
    pub destination_files: Vec<FileIdentity>,
    pub source_shard_count: u64,
    pub destination_shard_count: u64,
    pub tensor_count: u64,
    pub source_total_bytes: u64,
    pub destination_total_bytes: u64,
    pub tensors: Vec<TensorRelationship>,
    pub totals: BTreeMap<String, TensorTotals>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct VerificationCache {
    version: u32,
    checkpoint_root: String,
    manifest_blake3: String,
    files: Vec<CachedFileIdentity>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct CachedFileIdentity {
    file: FileIdentity,
    dev: u64,
    ino: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedManifest {
    pub manifest: RepackManifest,
    pub cache_hit: bool,
    pub bytes_hashed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerificationPhase {
    FullHash,
    CacheHit,
}

#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("manifest I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid repack manifest: {0}")]
    Invalid(String),
}

fn io_error(path: &Path, source: std::io::Error) -> ManifestError {
    ManifestError::Io {
        path: path.to_path_buf(),
        source,
    }
}

pub fn normalized_relative_path(path: &Path) -> Result<String, ManifestError> {
    if path.is_absolute() {
        return Err(ManifestError::Invalid(format!(
            "absolute path is forbidden: {}",
            path.display()
        )));
    }
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => parts.push(part.to_str().ok_or_else(|| {
                ManifestError::Invalid("non-UTF-8 relative path is unsupported".into())
            })?),
            Component::CurDir => {}
            _ => {
                return Err(ManifestError::Invalid(format!(
                    "non-normal relative path is forbidden: {}",
                    path.display()
                )));
            }
        }
    }
    if parts.iter().any(|part| part.contains('\\')) {
        return Err(ManifestError::Invalid(
            "backslash path separators are forbidden".into(),
        ));
    }
    if parts.is_empty() {
        return Err(ManifestError::Invalid("empty relative path".into()));
    }
    Ok(parts.join("/"))
}

fn hash_file(path: &Path) -> Result<(u64, String), ManifestError> {
    let mut file = File::open(path).map_err(|error| io_error(path, error))?;
    #[cfg(target_os = "macos")]
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
    let mut buffer = vec![0; HASH_BUFFER_BYTES];
    let mut hasher = blake3::Hasher::new();
    let mut size = 0u64;
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| io_error(path, error))?;
        if read == 0 {
            break;
        }
        size = size
            .checked_add(read as u64)
            .ok_or_else(|| ManifestError::Invalid("file size overflow".into()))?;
        hasher.update(&buffer[..read]);
    }
    Ok((size, hasher.finalize().to_hex().to_string()))
}

fn walk_files(
    root: &Path,
    current: &Path,
    result: &mut Vec<FileIdentity>,
) -> Result<(), ManifestError> {
    let entries = fs::read_dir(current).map_err(|error| io_error(current, error))?;
    let mut entries = entries
        .map(|entry| entry.map_err(|error| io_error(current, error)))
        .collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let file_type = entry.file_type().map_err(|error| io_error(&path, error))?;
        if file_type.is_symlink() {
            return Err(ManifestError::Invalid(format!(
                "symlink is forbidden in checkpoint tree: {}",
                path.display()
            )));
        }
        if file_type.is_dir() {
            walk_files(root, &path, result)?;
        } else if file_type.is_file() {
            let relative = path
                .strip_prefix(root)
                .map_err(|_| ManifestError::Invalid("checkpoint path escaped its root".into()))?;
            let normalized = normalized_relative_path(relative)?;
            if normalized == MANIFEST_FILE
                || normalized == MANIFEST_DIGEST_FILE
                || normalized == ".kaplumba-owner"
            {
                continue;
            }
            let (size_bytes, blake3) = hash_file(&path)?;
            result.push(FileIdentity {
                path: normalized,
                size_bytes,
                blake3,
            });
        } else {
            return Err(ManifestError::Invalid(format!(
                "unsupported checkpoint entry: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

pub fn inventory_files(root: &Path) -> Result<Vec<FileIdentity>, ManifestError> {
    let mut files = Vec::new();
    walk_files(root, root, &mut files)?;
    files.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(files)
}

fn inventory_cached_identities(
    root: &Path,
    expected_files: &[FileIdentity],
) -> Result<Vec<CachedFileIdentity>, ManifestError> {
    #[cfg(unix)]
    {
        let expected: BTreeMap<&str, &FileIdentity> = expected_files
            .iter()
            .map(|file| (file.path.as_str(), file))
            .collect();
        let mut paths = Vec::new();
        walk_file_paths(root, root, &mut paths)?;
        paths.sort_by(|left, right| left.0.cmp(&right.0));
        let mut observed = Vec::with_capacity(paths.len());
        for (relative, path) in paths {
            let Some(file) = expected.get(relative.as_str()) else {
                return Err(ManifestError::Invalid(format!(
                    "checkpoint file is not present in manifest: {relative}"
                )));
            };
            let metadata = fs::metadata(&path).map_err(|error| io_error(&path, error))?;
            let stat = metadata_cache_fields(&metadata);
            if metadata.len() != file.size_bytes {
                return Err(ManifestError::Invalid(format!(
                    "checkpoint file size changed for {relative}: expected {}, observed {}",
                    file.size_bytes,
                    metadata.len()
                )));
            }
            observed.push(CachedFileIdentity {
                file: (*file).clone(),
                dev: stat.0,
                ino: stat.1,
                mtime_sec: stat.2,
                mtime_nsec: stat.3,
                ctime_sec: stat.4,
                ctime_nsec: stat.5,
            });
        }
        if observed.len() != expected_files.len() {
            return Err(ManifestError::Invalid(format!(
                "checkpoint file set changed: manifest has {} files, observed {}",
                expected_files.len(),
                observed.len()
            )));
        }
        Ok(observed)
    }
    #[cfg(not(unix))]
    {
        let _ = (root, expected_files);
        Err(ManifestError::Invalid(
            "verification cache requires Unix file identity metadata".into(),
        ))
    }
}

#[cfg(unix)]
fn metadata_cache_fields(metadata: &fs::Metadata) -> (u64, u64, i64, i64, i64, i64) {
    use std::os::unix::fs::MetadataExt;
    (
        metadata.dev(),
        metadata.ino(),
        metadata.mtime(),
        metadata.mtime_nsec(),
        metadata.ctime(),
        metadata.ctime_nsec(),
    )
}

fn walk_file_paths(
    root: &Path,
    current: &Path,
    result: &mut Vec<(String, PathBuf)>,
) -> Result<(), ManifestError> {
    let entries = fs::read_dir(current).map_err(|error| io_error(current, error))?;
    let mut entries = entries
        .map(|entry| entry.map_err(|error| io_error(current, error)))
        .collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let file_type = entry.file_type().map_err(|error| io_error(&path, error))?;
        if file_type.is_symlink() {
            return Err(ManifestError::Invalid(format!(
                "symlink is forbidden in checkpoint tree: {}",
                path.display()
            )));
        }
        if file_type.is_dir() {
            walk_file_paths(root, &path, result)?;
        } else if file_type.is_file() {
            let relative = path
                .strip_prefix(root)
                .map_err(|_| ManifestError::Invalid("checkpoint path escaped its root".into()))?;
            let normalized = normalized_relative_path(relative)?;
            if normalized == MANIFEST_FILE
                || normalized == MANIFEST_DIGEST_FILE
                || normalized == ".kaplumba-owner"
            {
                continue;
            }
            result.push((normalized, path));
        } else {
            return Err(ManifestError::Invalid(format!(
                "unsupported checkpoint entry: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

pub fn hash_file_range(path: &Path, offset: u64, len: u64) -> Result<String, ManifestError> {
    let mut file = File::open(path).map_err(|error| io_error(path, error))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|error| io_error(path, error))?;
    let mut buffer = vec![0; HASH_BUFFER_BYTES];
    let mut remaining = len;
    let mut hasher = blake3::Hasher::new();
    while remaining > 0 {
        let count = usize::try_from(remaining.min(HASH_BUFFER_BYTES as u64))
            .map_err(|_| ManifestError::Invalid("range length overflow".into()))?;
        file.read_exact(&mut buffer[..count])
            .map_err(|error| io_error(path, error))?;
        hasher.update(&buffer[..count]);
        remaining -= count as u64;
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn validate_manifest(manifest: &RepackManifest) -> Result<(), ManifestError> {
    let mut source_paths = std::collections::BTreeSet::new();
    let mut destination_paths = std::collections::BTreeSet::new();
    let mut source_file_sizes = BTreeMap::new();
    let mut destination_file_sizes = BTreeMap::new();
    let mut source_bytes = 0u64;
    let mut destination_bytes = 0u64;
    let mut source_shards = 0u64;
    let mut destination_shards = 0u64;
    for file in manifest
        .source_files
        .iter()
        .chain(&manifest.destination_files)
    {
        if normalized_relative_path(Path::new(&file.path))? != file.path {
            return Err(ManifestError::Invalid(format!(
                "manifest path is not normalized: {}",
                file.path
            )));
        }
        if file.blake3.len() != 64 || !file.blake3.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(ManifestError::Invalid(format!(
                "invalid BLAKE3-256 digest for {}",
                file.path
            )));
        }
    }
    for file in &manifest.source_files {
        if !source_paths.insert(file.path.as_str()) {
            return Err(ManifestError::Invalid(format!(
                "duplicate source file path {}",
                file.path
            )));
        }
        source_file_sizes.insert(file.path.as_str(), file.size_bytes);
        source_bytes = source_bytes
            .checked_add(file.size_bytes)
            .ok_or_else(|| ManifestError::Invalid("source byte total overflow".into()))?;
        source_shards += u64::from(file.path.ends_with(".safetensors"));
    }
    for file in &manifest.destination_files {
        if !destination_paths.insert(file.path.as_str()) {
            return Err(ManifestError::Invalid(format!(
                "duplicate destination file path {}",
                file.path
            )));
        }
        destination_file_sizes.insert(file.path.as_str(), file.size_bytes);
        destination_bytes = destination_bytes
            .checked_add(file.size_bytes)
            .ok_or_else(|| ManifestError::Invalid("destination byte total overflow".into()))?;
        destination_shards += u64::from(file.path.ends_with(".safetensors"));
    }
    if source_bytes != manifest.source_total_bytes
        || destination_bytes != manifest.destination_total_bytes
        || source_shards != manifest.source_shard_count
        || destination_shards != manifest.destination_shard_count
        || manifest.tensor_count != manifest.tensors.len() as u64
    {
        return Err(ManifestError::Invalid(
            "manifest file, shard, tensor, or byte totals are inconsistent".into(),
        ));
    }
    let mut tensor_names = std::collections::BTreeSet::new();
    let mut derived_totals = BTreeMap::<String, TensorTotals>::new();
    for tensor in &manifest.tensors {
        if !tensor_names.insert(tensor.name.as_str()) {
            return Err(ManifestError::Invalid(format!(
                "duplicate tensor record {}",
                tensor.name
            )));
        }
        for path in [&tensor.source_shard, &tensor.destination_shard] {
            if normalized_relative_path(Path::new(path))? != *path {
                return Err(ManifestError::Invalid(format!(
                    "tensor shard path is not normalized: {path}"
                )));
            }
        }
        for (path, start, files, role) in [
            (
                tensor.source_shard.as_str(),
                tensor.source_start,
                &source_file_sizes,
                "source",
            ),
            (
                tensor.destination_shard.as_str(),
                tensor.destination_start,
                &destination_file_sizes,
                "destination",
            ),
        ] {
            let file_size = files.get(path).ok_or_else(|| {
                ManifestError::Invalid(format!(
                    "{role} tensor shard {path} is missing from file identities"
                ))
            })?;
            if start
                .checked_add(tensor.byte_len)
                .is_none_or(|end| end > *file_size)
            {
                return Err(ManifestError::Invalid(format!(
                    "{role} tensor range exceeds shard size for {}",
                    tensor.name
                )));
            }
        }
        if !matches!(
            tensor.transformation.as_str(),
            "copy" | "tile-grid-transpose"
        ) {
            return Err(ManifestError::Invalid(format!(
                "unsupported tensor transformation {}",
                tensor.transformation
            )));
        }
        if !matches!(
            tensor.class.as_str(),
            "copied" | "transformed" | "embedding" | "head" | "layer" | "vision"
        ) {
            return Err(ManifestError::Invalid(format!(
                "unsupported tensor class {}",
                tensor.class
            )));
        }
        for digest in [&tensor.source_blake3, &tensor.destination_blake3] {
            if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return Err(ManifestError::Invalid(format!(
                    "invalid tensor BLAKE3-256 digest for {}",
                    tensor.name
                )));
            }
        }
        let dtype_size = match tensor.dtype.as_str() {
            "Bool" | "U8" | "I8" => 1u64,
            "U16" | "I16" | "F16" | "BF16" => 2,
            "U32" | "I32" | "F32" => 4,
            "U64" | "I64" | "F64" => 8,
            other => {
                return Err(ManifestError::Invalid(format!(
                    "unsupported tensor dtype {other} for {}",
                    tensor.name
                )));
            }
        };
        for shape in [&tensor.source_shape, &tensor.destination_shape] {
            let elements = shape.iter().try_fold(1u64, |count, dimension| {
                count.checked_mul(u64::try_from(*dimension).ok()?)
            });
            if elements.and_then(|count| count.checked_mul(dtype_size)) != Some(tensor.byte_len) {
                return Err(ManifestError::Invalid(format!(
                    "tensor byte length disagrees with dtype/shape for {}",
                    tensor.name
                )));
            }
        }
        if tensor.transformation == "copy" && tensor.source_shape != tensor.destination_shape {
            return Err(ManifestError::Invalid(format!(
                "copied tensor shape changed for {}",
                tensor.name
            )));
        }
        if tensor.transformation == "tile-grid-transpose"
            && (tensor.source_shape.len() != 3
                || tensor.destination_shape
                    != [
                        tensor.source_shape[1],
                        tensor.source_shape[0],
                        tensor.source_shape[2],
                    ])
        {
            return Err(ManifestError::Invalid(format!(
                "transformed tensor shape is invalid for {}",
                tensor.name
            )));
        }
        for key in [
            tensor.class.as_str(),
            if tensor.transformation == "tile-grid-transpose" {
                "transformed"
            } else {
                "copied"
            },
        ] {
            let total = derived_totals.entry(key.to_owned()).or_default();
            total.tensors = total
                .tensors
                .checked_add(1)
                .ok_or_else(|| ManifestError::Invalid("manifest count overflow".into()))?;
            total.bytes = total
                .bytes
                .checked_add(tensor.byte_len)
                .ok_or_else(|| ManifestError::Invalid("manifest byte total overflow".into()))?;
        }
    }
    if derived_totals != manifest.totals {
        return Err(ManifestError::Invalid(
            "manifest per-class or transform totals are inconsistent".into(),
        ));
    }
    Ok(())
}

pub fn write_manifest(root: &Path, manifest: &RepackManifest) -> Result<(), ManifestError> {
    if manifest.schema_major != MANIFEST_MAJOR || manifest.schema_minor > MANIFEST_MINOR {
        return Err(ManifestError::Invalid("unsupported manifest schema".into()));
    }
    validate_manifest(manifest)?;
    let bytes = serde_json::to_vec_pretty(manifest)
        .map_err(|error| ManifestError::Invalid(error.to_string()))?;
    let digest = blake3::hash(&bytes).to_hex().to_string();
    let manifest_path = root.join(MANIFEST_FILE);
    let digest_path = root.join(MANIFEST_DIGEST_FILE);
    let mut file = File::create(&manifest_path).map_err(|error| io_error(&manifest_path, error))?;
    file.write_all(&bytes)
        .map_err(|error| io_error(&manifest_path, error))?;
    file.sync_all()
        .map_err(|error| io_error(&manifest_path, error))?;
    let mut sidecar = File::create(&digest_path).map_err(|error| io_error(&digest_path, error))?;
    sidecar
        .write_all(digest.as_bytes())
        .map_err(|error| io_error(&digest_path, error))?;
    sidecar
        .write_all(b"\n")
        .map_err(|error| io_error(&digest_path, error))?;
    sidecar
        .sync_all()
        .map_err(|error| io_error(&digest_path, error))
}

pub fn load_and_verify(root: &Path) -> Result<RepackManifest, ManifestError> {
    Ok(load_and_verify_with_cache(root)?.manifest)
}

pub fn load_and_verify_with_cache(root: &Path) -> Result<VerifiedManifest, ManifestError> {
    load_and_verify_using_cache_dir(root, None)
}

pub fn load_and_verify_with_cache_progress(
    root: &Path,
    on_phase: impl FnMut(VerificationPhase),
) -> Result<VerifiedManifest, ManifestError> {
    load_and_verify_using_cache_dir_with_progress(root, None, on_phase)
}

fn load_and_verify_using_cache_dir(
    root: &Path,
    cache_dir_override: Option<&Path>,
) -> Result<VerifiedManifest, ManifestError> {
    load_and_verify_using_cache_dir_with_progress_and_hook(root, cache_dir_override, |_| {}, || {})
}

#[cfg(test)]
fn load_and_verify_using_cache_dir_with_hook(
    root: &Path,
    cache_dir_override: Option<&Path>,
    after_hash: impl FnOnce(),
) -> Result<VerifiedManifest, ManifestError> {
    load_and_verify_using_cache_dir_with_progress_and_hook(
        root,
        cache_dir_override,
        |_| {},
        after_hash,
    )
}

fn load_and_verify_using_cache_dir_with_progress(
    root: &Path,
    cache_dir_override: Option<&Path>,
    on_phase: impl FnMut(VerificationPhase),
) -> Result<VerifiedManifest, ManifestError> {
    load_and_verify_using_cache_dir_with_progress_and_hook(
        root,
        cache_dir_override,
        on_phase,
        || {},
    )
}

fn load_and_verify_using_cache_dir_with_progress_and_hook(
    root: &Path,
    cache_dir_override: Option<&Path>,
    mut on_phase: impl FnMut(VerificationPhase),
    after_hash: impl FnOnce(),
) -> Result<VerifiedManifest, ManifestError> {
    let manifest_path = root.join(MANIFEST_FILE);
    let digest_path = root.join(MANIFEST_DIGEST_FILE);
    let bytes = fs::read(&manifest_path).map_err(|error| io_error(&manifest_path, error))?;
    let observed_digest = blake3::hash(&bytes).to_hex().to_string();
    let expected_digest = fs::read_to_string(&digest_path)
        .map_err(|error| io_error(&digest_path, error))?
        .trim()
        .to_owned();
    if expected_digest != observed_digest {
        return Err(ManifestError::Invalid(format!(
            "manifest sidecar digest mismatch: expected {expected_digest}, observed {observed_digest}"
        )));
    }
    let manifest: RepackManifest = serde_json::from_slice(&bytes)
        .map_err(|error| ManifestError::Invalid(format!("manifest JSON: {error}")))?;
    if manifest.schema_major != MANIFEST_MAJOR || manifest.schema_minor > MANIFEST_MINOR {
        return Err(ManifestError::Invalid(format!(
            "unsupported schema {}.{}",
            manifest.schema_major, manifest.schema_minor
        )));
    }
    validate_manifest(&manifest)?;

    let canonical_root = fs::canonicalize(root).map_err(|error| io_error(root, error))?;
    let expected_root = canonical_root.to_string_lossy().into_owned();
    let cache_path = verification_cache_path(&canonical_root, &observed_digest, cache_dir_override);
    let prior_cache = cache_path.as_ref().and_then(|path| {
        fs::read(path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<VerificationCache>(&bytes).ok())
    });
    if let (Some(cache), Some(_cache_path)) = (&prior_cache, &cache_path) {
        if cache.version == VERIFICATION_CACHE_VERSION
            && cache.checkpoint_root == expected_root
            && cache.manifest_blake3 == observed_digest
            && cache
                .files
                .iter()
                .map(|entry| &entry.file)
                .eq(manifest.destination_files.iter())
            && inventory_cached_identities(root, &manifest.destination_files)
                .is_ok_and(|observed| observed == cache.files)
        {
            on_phase(VerificationPhase::CacheHit);
            return Ok(VerifiedManifest {
                manifest,
                cache_hit: true,
                bytes_hashed: 0,
            });
        }
    }

    on_phase(VerificationPhase::FullHash);
    let before = inventory_cached_identities(root, &manifest.destination_files).ok();
    let observed_files = inventory_files(root)?;
    if observed_files != manifest.destination_files {
        let count = observed_files.len().max(manifest.destination_files.len());
        for index in 0..count {
            let expected = manifest.destination_files.get(index);
            let observed = observed_files.get(index);
            if expected != observed {
                let path = expected
                    .map(|file| file.path.as_str())
                    .or_else(|| observed.map(|file| file.path.as_str()))
                    .unwrap_or("<unknown>");
                return Err(ManifestError::Invalid(format!(
                    "destination file identity mismatch for {path}: expected {expected:?}, observed {observed:?}"
                )));
            }
        }
    }
    let bytes_hashed = observed_files
        .iter()
        .try_fold(0_u64, |sum, file| sum.checked_add(file.size_bytes))
        .ok_or_else(|| ManifestError::Invalid("verified byte count overflow".into()))?;
    after_hash();
    let after = inventory_cached_identities(root, &manifest.destination_files)?;
    if before.as_ref().is_some_and(|before| before != &after) {
        return Err(ManifestError::Invalid(
            "checkpoint files changed while their contents were being verified".into(),
        ));
    }
    if let Some(cache_path) = cache_path {
        let cache = VerificationCache {
            version: VERIFICATION_CACHE_VERSION,
            checkpoint_root: expected_root,
            manifest_blake3: observed_digest,
            files: after,
        };
        if let Err(error) = write_verification_cache(&cache_path, &cache) {
            eprintln!(
                "warning: verified checkpoint, but could not save verification cache at {}: {error}",
                cache_path.display()
            );
        }
    }
    Ok(VerifiedManifest {
        manifest,
        cache_hit: false,
        bytes_hashed,
    })
}

fn verification_cache_path(
    root: &Path,
    manifest_digest: &str,
    cache_dir_override: Option<&Path>,
) -> Option<PathBuf> {
    let cache_root = cache_dir_override.map(Path::to_path_buf).or_else(|| {
        std::env::var_os("KAPLUMBA_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".kaplumba")))
            .map(|root| root.join("cache/checkpoint-verification"))
    })?;
    let mut key = blake3::Hasher::new();
    key.update(root.as_os_str().to_string_lossy().as_bytes());
    key.update(&[0]);
    key.update(manifest_digest.as_bytes());
    Some(cache_root.join(format!("{}.json", key.finalize().to_hex())))
}

fn write_verification_cache(path: &Path, cache: &VerificationCache) -> Result<(), ManifestError> {
    let parent = path
        .parent()
        .ok_or_else(|| ManifestError::Invalid("cache path has no parent directory".into()))?;
    fs::create_dir_all(parent).map_err(|error| io_error(parent, error))?;
    let bytes = serde_json::to_vec(cache)
        .map_err(|error| ManifestError::Invalid(format!("verification cache JSON: {error}")))?;
    let id = NEXT_CACHE_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let mut temp_path = path.as_os_str().to_os_string();
    temp_path.push(format!(".{}.{}.tmp", std::process::id(), id));
    let temp_path = PathBuf::from(temp_path);
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .map_err(|error| io_error(&temp_path, error))?;
        file.write_all(&bytes)
            .map_err(|error| io_error(&temp_path, error))?;
        file.sync_all()
            .map_err(|error| io_error(&temp_path, error))?;
        fs::rename(&temp_path, path).map_err(|error| io_error(path, error))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_dir() -> PathBuf {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("kaplumba-manifest-{}-{id}", std::process::id()))
    }

    fn fixture_manifest(root: &Path) -> RepackManifest {
        let payload = root.join("weights.bin");
        fs::write(&payload, b"stable payload").unwrap();
        RepackManifest {
            schema_major: MANIFEST_MAJOR,
            schema_minor: MANIFEST_MINOR,
            repacker_name: "test-repacker".into(),
            repacker_version: "0.1.0".into(),
            source_format: FormatDescriptor {
                bits: 4,
                codebook: "mcg".into(),
                layout: "rowmajor".into(),
            },
            destination_format: FormatDescriptor {
                bits: 4,
                codebook: "mcg".into(),
                layout: "colmajor".into(),
            },
            source_files: vec![],
            destination_files: inventory_files(root).unwrap(),
            source_shard_count: 0,
            destination_shard_count: 0,
            tensor_count: 0,
            source_total_bytes: 0,
            destination_total_bytes: 14,
            tensors: vec![],
            totals: BTreeMap::new(),
        }
    }

    #[test]
    fn normalizes_relative_paths_and_rejects_escape_or_platform_ambiguity() {
        assert_eq!(
            normalized_relative_path(Path::new("./nested/file.bin")).unwrap(),
            "nested/file.bin"
        );
        assert!(normalized_relative_path(Path::new("../outside")).is_err());
        assert!(normalized_relative_path(Path::new("nested\\file.bin")).is_err());
        assert!(normalized_relative_path(Path::new("/absolute/file")).is_err());
    }

    #[test]
    fn records_the_blake3_256_empty_file_vector() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("empty"), []).unwrap();
        let inventory = inventory_files(&root).unwrap();
        assert_eq!(inventory[0].size_bytes, 0);
        assert_eq!(
            inventory[0].blake3,
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn verifies_versioned_manifest_sidecar_and_all_files() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();
        assert_eq!(load_and_verify(&root).unwrap(), manifest);
        fs::write(root.join("weights.bin"), b"mutated payload").unwrap();
        let error = load_and_verify(&root).unwrap_err().to_string();
        assert!(error.contains("weights.bin"), "{error}");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn verification_cache_hashes_cold_hits_warm_and_rehashes_changed_payload() {
        let root = temp_dir();
        let cache = temp_dir().with_extension("cache");
        fs::create_dir_all(&root).unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();

        let mut cold_phases = Vec::new();
        let cold = load_and_verify_using_cache_dir_with_progress(&root, Some(&cache), |phase| {
            cold_phases.push(phase)
        })
        .unwrap();
        assert!(!cold.cache_hit);
        assert_eq!(cold.bytes_hashed, 14);
        assert_eq!(cold_phases, [VerificationPhase::FullHash]);
        let mut warm_phases = Vec::new();
        let warm = load_and_verify_using_cache_dir_with_progress(&root, Some(&cache), |phase| {
            warm_phases.push(phase)
        })
        .unwrap();
        assert!(warm.cache_hit);
        assert_eq!(warm.bytes_hashed, 0);
        assert_eq!(warm_phases, [VerificationPhase::CacheHit]);

        fs::write(root.join("weights.bin"), b"broken payload").unwrap();
        let changed = load_and_verify_using_cache_dir(&root, Some(&cache))
            .unwrap_err()
            .to_string();
        assert!(changed.contains("weights.bin"), "{changed}");

        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(cache).unwrap();
    }

    #[test]
    fn truncated_payload_misses_cache_and_fails_full_hash() {
        let root = temp_dir();
        let cache = temp_dir().with_extension("cache");
        fs::create_dir_all(&root).unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();
        let first = load_and_verify_using_cache_dir(&root, Some(&cache)).unwrap();
        assert!(!first.cache_hit);
        assert!(
            load_and_verify_using_cache_dir(&root, Some(&cache))
                .unwrap()
                .cache_hit
        );

        fs::write(root.join("weights.bin"), b"short").unwrap();
        let error = load_and_verify_using_cache_dir(&root, Some(&cache))
            .unwrap_err()
            .to_string();
        assert!(error.contains("weights.bin"), "{error}");

        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(cache).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_payload_fails_verification_without_accepting_cache() {
        use std::os::unix::fs::PermissionsExt;

        if unsafe { libc::geteuid() } == 0 {
            eprintln!("skip permission check when tests run as root");
            return;
        }
        let root = temp_dir();
        let cache = temp_dir().with_extension("cache");
        fs::create_dir_all(&root).unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();
        let payload = root.join("weights.bin");
        let mut permissions = fs::metadata(&payload).unwrap().permissions();
        let original_mode = permissions.mode();
        permissions.set_mode(original_mode & !0o444);
        fs::set_permissions(&payload, permissions).unwrap();

        let result = load_and_verify_using_cache_dir(&root, Some(&cache));
        let mut permissions = fs::metadata(&payload).unwrap().permissions();
        permissions.set_mode(original_mode);
        fs::set_permissions(&payload, permissions).unwrap();
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains("Permission denied") || error.contains("os error 13"),
            "{error}"
        );

        fs::remove_dir_all(root).unwrap();
        if cache.exists() {
            fs::remove_dir_all(cache).unwrap();
        }
    }

    #[test]
    fn malformed_verification_cache_falls_back_to_full_hash() {
        let root = temp_dir();
        let cache = temp_dir().with_extension("cache");
        fs::create_dir_all(&root).unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();
        let canonical_root = fs::canonicalize(&root).unwrap();
        let digest = blake3::hash(&fs::read(root.join(MANIFEST_FILE)).unwrap())
            .to_hex()
            .to_string();
        let cache_path = verification_cache_path(&canonical_root, &digest, Some(&cache)).unwrap();
        fs::create_dir_all(cache_path.parent().unwrap()).unwrap();
        fs::write(&cache_path, b"not json").unwrap();

        let result = load_and_verify_using_cache_dir(&root, Some(&cache)).unwrap();
        assert!(!result.cache_hit);
        assert_eq!(result.bytes_hashed, 14);

        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(cache).unwrap();
    }

    #[test]
    fn cache_write_failure_does_not_fail_successful_verification() {
        let root = temp_dir();
        let cache = temp_dir();
        fs::create_dir_all(&root).unwrap();
        fs::write(&cache, b"cache directory blocked").unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();

        let result = load_and_verify_using_cache_dir(&root, Some(&cache)).unwrap();
        assert!(!result.cache_hit);
        assert_eq!(result.bytes_hashed, 14);

        fs::remove_dir_all(root).unwrap();
        fs::remove_file(cache).unwrap();
    }

    #[test]
    fn cache_misses_when_manifest_file_inode_is_replaced() {
        let root = temp_dir();
        let cache = temp_dir().with_extension("cache");
        fs::create_dir_all(&root).unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();
        assert!(
            !load_and_verify_using_cache_dir(&root, Some(&cache))
                .unwrap()
                .cache_hit
        );
        assert!(
            load_and_verify_using_cache_dir(&root, Some(&cache))
                .unwrap()
                .cache_hit
        );

        fs::write(root.join("replacement"), b"stable payload").unwrap();
        fs::rename(root.join("replacement"), root.join("weights.bin")).unwrap();
        let replaced = load_and_verify_using_cache_dir(&root, Some(&cache)).unwrap();
        assert!(!replaced.cache_hit);
        assert_eq!(replaced.bytes_hashed, 14);

        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(cache).unwrap();
    }

    #[test]
    fn same_size_edit_with_restored_mtime_still_misses_by_change_time() {
        let root = temp_dir();
        let cache = temp_dir().with_extension("cache");
        fs::create_dir_all(&root).unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();
        load_and_verify_using_cache_dir(&root, Some(&cache)).unwrap();

        let payload = root.join("weights.bin");
        let original_mtime = fs::metadata(&payload).unwrap().modified().unwrap();
        fs::write(&payload, b"broken payload").unwrap();
        fs::File::options()
            .write(true)
            .open(&payload)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(original_mtime))
            .unwrap();
        let error = load_and_verify_using_cache_dir(&root, Some(&cache))
            .unwrap_err()
            .to_string();
        assert!(error.contains("weights.bin"), "{error}");

        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(cache).unwrap();
    }

    #[test]
    fn cache_rejects_added_removed_and_symlinked_checkpoint_entries() {
        let root = temp_dir();
        let cache = temp_dir().with_extension("cache");
        fs::create_dir_all(&root).unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();
        load_and_verify_using_cache_dir(&root, Some(&cache)).unwrap();

        fs::write(root.join("extra.bin"), b"extra").unwrap();
        let added = load_and_verify_using_cache_dir(&root, Some(&cache))
            .unwrap_err()
            .to_string();
        assert!(added.contains("extra.bin"), "{added}");
        fs::remove_file(root.join("extra.bin")).unwrap();

        fs::remove_file(root.join("weights.bin")).unwrap();
        let removed = load_and_verify_using_cache_dir(&root, Some(&cache))
            .unwrap_err()
            .to_string();
        assert!(removed.contains("weights.bin"), "{removed}");
        fs::write(root.join("weights.bin"), b"stable payload").unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(root.join("weights.bin"), root.join("linked.bin")).unwrap();
            let linked = load_and_verify_using_cache_dir(&root, Some(&cache))
                .unwrap_err()
                .to_string();
            assert!(linked.contains("symlink is forbidden"), "{linked}");
        }

        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(cache).unwrap();
    }

    #[test]
    fn cache_keys_are_isolated_by_canonical_checkpoint_root() {
        let root_a = temp_dir();
        let root_b = temp_dir();
        let cache = temp_dir().with_extension("cache");
        fs::create_dir_all(&root_a).unwrap();
        fs::create_dir_all(&root_b).unwrap();
        let manifest_a = fixture_manifest(&root_a);
        let manifest_b = fixture_manifest(&root_b);
        assert_eq!(manifest_a.destination_files, manifest_b.destination_files);
        write_manifest(&root_a, &manifest_a).unwrap();
        write_manifest(&root_b, &manifest_b).unwrap();
        let digest = blake3::hash(&fs::read(root_a.join(MANIFEST_FILE)).unwrap())
            .to_hex()
            .to_string();
        let path_a =
            verification_cache_path(&fs::canonicalize(&root_a).unwrap(), &digest, Some(&cache))
                .unwrap();
        let path_b =
            verification_cache_path(&fs::canonicalize(&root_b).unwrap(), &digest, Some(&cache))
                .unwrap();
        assert_ne!(path_a, path_b);

        for root in [&root_a, &root_b] {
            let cold = load_and_verify_using_cache_dir(root, Some(&cache)).unwrap();
            assert!(!cold.cache_hit);
            assert_eq!(cold.bytes_hashed, 14);
            assert!(
                load_and_verify_using_cache_dir(root, Some(&cache))
                    .unwrap()
                    .cache_hit
            );
        }

        fs::remove_dir_all(root_a).unwrap();
        fs::remove_dir_all(root_b).unwrap();
        fs::remove_dir_all(cache).unwrap();
    }

    #[test]
    fn mutation_after_cold_hash_prevents_cache_acceptance() {
        let root = temp_dir();
        let cache = temp_dir().with_extension("cache");
        fs::create_dir_all(&root).unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();

        let result = load_and_verify_using_cache_dir_with_hook(&root, Some(&cache), || {
            fs::write(root.join("weights.bin"), b"broken payload").unwrap();
        });
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains("changed while their contents were being verified"),
            "{error}"
        );
        assert!(!cache.exists());

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_manifest_sidecar_mismatch() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let manifest = fixture_manifest(&root);
        write_manifest(&root, &manifest).unwrap();
        let path = root.join(MANIFEST_FILE);
        let mut bytes = fs::read(&path).unwrap();
        bytes.push(b' ');
        fs::write(path, bytes).unwrap();
        assert!(
            load_and_verify(&root)
                .unwrap_err()
                .to_string()
                .contains("sidecar digest mismatch")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_unknown_major_version_even_with_matching_sidecar() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let mut manifest = fixture_manifest(&root);
        manifest.schema_major += 1;
        let bytes = serde_json::to_vec_pretty(&manifest).unwrap();
        let digest = blake3::hash(&bytes).to_hex().to_string();
        fs::write(root.join(MANIFEST_FILE), bytes).unwrap();
        fs::write(root.join(MANIFEST_DIGEST_FILE), format!("{digest}\n")).unwrap();
        assert!(
            load_and_verify(&root)
                .unwrap_err()
                .to_string()
                .contains("unsupported schema")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_inconsistent_record_and_file_totals() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let mut manifest = fixture_manifest(&root);
        manifest.destination_total_bytes += 1;
        assert!(
            write_manifest(&root, &manifest)
                .unwrap_err()
                .to_string()
                .contains("totals are inconsistent")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn roundtrips_copied_transformed_vision_embedding_and_head_records() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let mut manifest = fixture_manifest(&root);
        fs::write(root.join("weights.safetensors"), vec![0u8; 256]).unwrap();
        manifest.destination_files = inventory_files(&root).unwrap();
        manifest.destination_shard_count = 1;
        manifest.destination_total_bytes = manifest
            .destination_files
            .iter()
            .map(|file| file.size_bytes)
            .sum();
        manifest.source_files = vec![FileIdentity {
            path: "weights.safetensors".into(),
            size_bytes: 256,
            blake3: "a".repeat(64),
        }];
        manifest.source_shard_count = 1;
        manifest.source_total_bytes = 256;
        let records = [
            (
                "layer.trellis",
                "layer",
                "tile-grid-transpose",
                vec![1, 2, 4],
                vec![2, 1, 4],
                16,
            ),
            ("embedding.weight", "embedding", "copy", vec![2], vec![2], 4),
            ("lm_head.trellis", "head", "copy", vec![2], vec![2], 4),
            ("vision.proj", "vision", "copy", vec![2], vec![2], 4),
            ("norm.weight", "copied", "copy", vec![2], vec![2], 4),
        ];
        for (name, class, transformation, source_shape, destination_shape, byte_len) in records {
            let total_key = if transformation == "tile-grid-transpose" {
                "transformed"
            } else {
                "copied"
            };
            for key in [class, total_key] {
                let total = manifest.totals.entry(key.into()).or_default();
                total.tensors += 1;
                total.bytes += byte_len;
            }
            manifest.tensors.push(TensorRelationship {
                name: name.into(),
                source_shard: "weights.safetensors".into(),
                destination_shard: "weights.safetensors".into(),
                source_start: 64,
                destination_start: 128,
                byte_len,
                dtype: "U16".into(),
                source_shape,
                destination_shape,
                source_blake3: "b".repeat(64),
                destination_blake3: "c".repeat(64),
                transformation: transformation.into(),
                rate: Some(4),
                codebook: Some("mcg".into()),
                layout: Some(
                    if transformation == "tile-grid-transpose" {
                        "colmajor"
                    } else {
                        "rowmajor"
                    }
                    .into(),
                ),
                class: class.into(),
            });
        }
        manifest.tensor_count = manifest.tensors.len() as u64;
        write_manifest(&root, &manifest).unwrap();
        assert_eq!(load_and_verify(&root).unwrap(), manifest);
        fs::remove_dir_all(root).unwrap();
    }
}
