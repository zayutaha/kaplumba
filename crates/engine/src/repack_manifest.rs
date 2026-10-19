//! Versioned integrity manifest for transactionally repacked EXL3 checkpoints.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

pub const MANIFEST_FILE: &str = "kaplumba-repack-manifest.json";
pub const MANIFEST_DIGEST_FILE: &str = "kaplumba-repack-manifest.blake3";
pub const MANIFEST_MAJOR: u16 = 1;
pub const MANIFEST_MINOR: u16 = 0;
const HASH_BUFFER_BYTES: usize = 8 * 1024 * 1024;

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
    Ok(manifest)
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
