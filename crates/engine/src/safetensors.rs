use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;

use crate::config::{
    ConfigError, Exl3Codebook, Exl3Layout, Gemma4Config, GenerationConfig, MCG_MULTIPLIER,
    MUL1_MULTIPLIER, QuantizationConfig, TensorStorage, load_config, load_generation_config,
    load_quantization_config,
};
use crate::repack_manifest::{
    self, FormatDescriptor, MANIFEST_FILE, RepackManifest, TensorRelationship,
};

const MAX_HEADER_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum SafetensorError {
    #[error("failed to read {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("invalid JSON in {path}: {source}")]
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("invalid safetensors metadata in {path}: {message}")]
    Invalid { path: PathBuf, message: String },
    #[error("invalid model metadata: {0}")]
    Metadata(String),
}

#[derive(Debug, Error)]
pub enum MetadataError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Safe(#[from] SafetensorError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
}

impl DType {
    pub fn from_safetensors(value: &str) -> Result<Self, String> {
        match value {
            "BOOL" => Ok(Self::Bool),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "U16" => Ok(Self::U16),
            "I16" => Ok(Self::I16),
            "U32" => Ok(Self::U32),
            "I32" => Ok(Self::I32),
            "U64" => Ok(Self::U64),
            "I64" => Ok(Self::I64),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F32" => Ok(Self::F32),
            "F64" => Ok(Self::F64),
            other => Err(format!("unsupported safetensors dtype {other}")),
        }
    }

    pub fn from_torch_name(value: &str) -> Result<Self, String> {
        match value {
            "torch.bool" | "bool" => Ok(Self::Bool),
            "torch.uint8" | "u8" => Ok(Self::U8),
            "torch.int8" | "i8" => Ok(Self::I8),
            "torch.uint16" | "u16" => Ok(Self::U16),
            "torch.int16" | "i16" => Ok(Self::I16),
            "torch.uint32" | "u32" => Ok(Self::U32),
            "torch.int32" | "i32" => Ok(Self::I32),
            "torch.uint64" | "u64" => Ok(Self::U64),
            "torch.int64" | "i64" => Ok(Self::I64),
            "torch.float16" | "f16" => Ok(Self::F16),
            "torch.bfloat16" | "bf16" => Ok(Self::BF16),
            "torch.float32" | "f32" => Ok(Self::F32),
            "torch.float64" | "f64" => Ok(Self::F64),
            other => Err(format!("unsupported torch dtype {other}")),
        }
    }

    pub fn size_bytes(self) -> u64 {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

impl TensorInfo {
    pub fn byte_len(&self) -> u64 {
        self.end - self.start
    }

    pub fn element_count(&self) -> Option<u64> {
        self.shape.iter().try_fold(1_u64, |count, &dimension| {
            count.checked_mul(dimension as u64)
        })
    }
}

#[derive(Debug, Clone)]
pub struct ShardHeader {
    pub path: PathBuf,
    pub file_size: u64,
    pub header_len: u64,
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl ShardHeader {
    pub fn payload_start(&self) -> u64 {
        8 + self.header_len
    }

    pub fn absolute_range(&self, name: &str) -> Option<(u64, u64)> {
        let tensor = self.tensors.get(name)?;
        Some((
            self.payload_start().checked_add(tensor.start)?,
            self.payload_start().checked_add(tensor.end)?,
        ))
    }
}

#[derive(Debug, Clone)]
pub struct SafeTensorsIndex {
    pub metadata: BTreeMap<String, Value>,
    pub weight_map: BTreeMap<String, String>,
}

impl SafeTensorsIndex {
    pub fn total_size(&self) -> Option<u64> {
        self.metadata.get("total_size").and_then(Value::as_u64)
    }
}

#[derive(Debug, Clone)]
pub struct TextTensorSelection {
    pub index: SafeTensorsIndex,
    pub shards: BTreeMap<String, ShardHeader>,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub tensor_shards: BTreeMap<String, String>,
    pub excluded_vision: Vec<String>,
    pub all_bytes: u64,
    pub text_bytes: u64,
}

/// Vision payload bytes whose file pages also contain at least one text tensor.
/// Those bytes remain unmapped as tensors, but a page rounded around a text
/// view can still fault the adjacent vision bytes into the file cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisionPageOverlap {
    pub shared_page_count: u64,
    pub vision_bytes_on_shared_pages: u64,
}

impl TextTensorSelection {
    /// Count page-rounded text/vision overlap without touching tensor payloads.
    pub fn vision_page_overlap(
        &self,
        page_size: u64,
    ) -> Result<VisionPageOverlap, SafetensorError> {
        if page_size == 0 || !page_size.is_power_of_two() {
            return Err(SafetensorError::Metadata(format!(
                "invalid VM page size {page_size}"
            )));
        }
        let mut total = VisionPageOverlap::default();
        for shard in self.shards.values() {
            let mut text_pages = Vec::new();
            let mut vision_pages = Vec::new();
            let mut vision_ranges = Vec::new();
            for tensor in shard.tensors.values() {
                let start = shard
                    .payload_start()
                    .checked_add(tensor.start)
                    .ok_or_else(|| SafetensorError::Metadata("tensor offset overflow".into()))?;
                let end = shard
                    .payload_start()
                    .checked_add(tensor.end)
                    .ok_or_else(|| SafetensorError::Metadata("tensor offset overflow".into()))?;
                if start == end {
                    continue;
                }
                let first_page = start / page_size;
                let end_page = end
                    .checked_add(page_size - 1)
                    .ok_or_else(|| SafetensorError::Metadata("page offset overflow".into()))?
                    / page_size;
                if is_vision_tensor_name(&tensor.name) {
                    vision_pages.push((first_page, end_page));
                    vision_ranges.push((start, end));
                } else {
                    text_pages.push((first_page, end_page));
                }
            }
            let text_pages = merge_page_ranges(text_pages);
            let vision_pages = merge_page_ranges(vision_pages);
            let mut shared_pages = Vec::new();
            let (mut ti, mut vi) = (0, 0);
            while ti < text_pages.len() && vi < vision_pages.len() {
                let start = text_pages[ti].0.max(vision_pages[vi].0);
                let end = text_pages[ti].1.min(vision_pages[vi].1);
                if start < end {
                    shared_pages.push((start, end));
                    total.shared_page_count = total
                        .shared_page_count
                        .checked_add(end - start)
                        .ok_or_else(|| SafetensorError::Metadata("page count overflow".into()))?;
                }
                if text_pages[ti].1 <= vision_pages[vi].1 {
                    ti += 1;
                } else {
                    vi += 1;
                }
            }
            for (start, end) in vision_ranges {
                for &(page_start, page_end) in &shared_pages {
                    let shared_start = page_start.checked_mul(page_size).ok_or_else(|| {
                        SafetensorError::Metadata("page byte offset overflow".into())
                    })?;
                    let shared_end = page_end.checked_mul(page_size).ok_or_else(|| {
                        SafetensorError::Metadata("page byte offset overflow".into())
                    })?;
                    let overlap = end.min(shared_end).saturating_sub(start.max(shared_start));
                    total.vision_bytes_on_shared_pages = total
                        .vision_bytes_on_shared_pages
                        .checked_add(overlap)
                        .ok_or_else(|| SafetensorError::Metadata("byte count overflow".into()))?;
                }
            }
        }
        Ok(total)
    }
}

fn merge_page_ranges(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

impl TextTensorSelection {
    pub fn shard_for(&self, name: &str) -> Option<&str> {
        self.tensor_shards.get(name).map(String::as_str)
    }

    pub fn absolute_range(&self, name: &str) -> Option<(u64, u64)> {
        let shard = self.shards.get(self.shard_for(name)?)?;
        shard.absolute_range(name)
    }
}

#[derive(Debug, Clone)]
pub struct CheckpointMetadata {
    pub config: Gemma4Config,
    pub generation: GenerationConfig,
    pub quantization: QuantizationConfig,
    pub selection: TextTensorSelection,
}

pub fn read_shard_header(path: &Path) -> Result<ShardHeader, SafetensorError> {
    let mut file = File::open(path).map_err(|source| SafetensorError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_size = file
        .metadata()
        .map_err(|source| SafetensorError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    let mut length_bytes = [0_u8; 8];
    file.read_exact(&mut length_bytes)
        .map_err(|source| SafetensorError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let header_len = u64::from_le_bytes(length_bytes);
    if !(2..=MAX_HEADER_BYTES).contains(&header_len) {
        return Err(SafetensorError::Invalid {
            path: path.to_path_buf(),
            message: format!("header length {header_len} is outside the allowed range"),
        });
    }
    let payload_start = 8_u64
        .checked_add(header_len)
        .ok_or_else(|| SafetensorError::Invalid {
            path: path.to_path_buf(),
            message: "header length overflows".to_string(),
        })?;
    if payload_start > file_size {
        return Err(SafetensorError::Invalid {
            path: path.to_path_buf(),
            message: "header extends beyond file".to_string(),
        });
    }
    let header_len_usize = usize::try_from(header_len).map_err(|_| SafetensorError::Invalid {
        path: path.to_path_buf(),
        message: "header length does not fit usize".to_string(),
    })?;
    let mut header_bytes = vec![0_u8; header_len_usize];
    file.read_exact(&mut header_bytes)
        .map_err(|source| SafetensorError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let entries: BTreeMap<String, Value> =
        serde_json::from_slice(&header_bytes).map_err(|source| SafetensorError::Json {
            path: path.to_path_buf(),
            source,
        })?;
    let mut tensors = BTreeMap::new();
    for (name, value) in entries {
        if name == "__metadata__" {
            continue;
        }
        let object = value.as_object().ok_or_else(|| SafetensorError::Invalid {
            path: path.to_path_buf(),
            message: format!("tensor {name} is not an object"),
        })?;
        let dtype_name = object.get("dtype").and_then(Value::as_str).ok_or_else(|| {
            SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("tensor {name} has no dtype"),
            }
        })?;
        let dtype =
            DType::from_safetensors(dtype_name).map_err(|message| SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("tensor {name}: {message}"),
            })?;
        let shape = object
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("tensor {name} has no shape"),
            })?
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| SafetensorError::Invalid {
                        path: path.to_path_buf(),
                        message: format!("tensor {name} has an invalid shape"),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let offsets = object
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("tensor {name} has no data_offsets"),
            })?;
        if offsets.len() != 2 {
            return Err(SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("tensor {name} must have two data offsets"),
            });
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("tensor {name} has an invalid start offset"),
            })?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("tensor {name} has an invalid end offset"),
            })?;
        if end < start {
            return Err(SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("tensor {name} has reversed data offsets"),
            });
        }
        let element_count = shape.iter().try_fold(1_u64, |count, &dimension| {
            count.checked_mul(dimension as u64)
        });
        let element_count = element_count.ok_or_else(|| SafetensorError::Invalid {
            path: path.to_path_buf(),
            message: format!("tensor {name} shape overflows"),
        })?;
        let expected_bytes = element_count
            .checked_mul(dtype.size_bytes())
            .ok_or_else(|| SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("tensor {name} byte size overflows"),
            })?;
        if end - start != expected_bytes {
            return Err(SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!(
                    "tensor {name} byte size {} does not match shape and dtype size {}",
                    end - start,
                    expected_bytes
                ),
            });
        }
        let absolute_end =
            payload_start
                .checked_add(end)
                .ok_or_else(|| SafetensorError::Invalid {
                    path: path.to_path_buf(),
                    message: format!("tensor {name} end offset overflows"),
                })?;
        if absolute_end > file_size {
            return Err(SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("tensor {name} extends beyond file"),
            });
        }
        tensors.insert(
            name.clone(),
            TensorInfo {
                name,
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    if tensors.is_empty() {
        return Err(SafetensorError::Invalid {
            path: path.to_path_buf(),
            message: "header contains no tensors".to_string(),
        });
    }
    let mut ordered: Vec<&TensorInfo> = tensors.values().collect();
    ordered.sort_by_key(|tensor| (tensor.start, tensor.end));
    for pair in ordered.windows(2) {
        if pair[1].start < pair[0].end {
            return Err(SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!(
                    "tensor ranges overlap: {} and {}",
                    pair[0].name, pair[1].name
                ),
            });
        }
    }
    Ok(ShardHeader {
        path: path.to_path_buf(),
        file_size,
        header_len,
        tensors,
    })
}

pub fn read_index(path: &Path) -> Result<SafeTensorsIndex, SafetensorError> {
    let mut file = File::open(path).map_err(|source| SafetensorError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|source| SafetensorError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let raw: RawIndex = serde_json::from_slice(&bytes).map_err(|source| SafetensorError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    if raw.weight_map.is_empty() {
        return Err(SafetensorError::Invalid {
            path: path.to_path_buf(),
            message: "weight_map is empty".to_string(),
        });
    }
    for (tensor, shard) in &raw.weight_map {
        if tensor.is_empty() || !is_safe_shard_name(shard) {
            return Err(SafetensorError::Invalid {
                path: path.to_path_buf(),
                message: format!("invalid weight_map entry {tensor} -> {shard}"),
            });
        }
    }
    Ok(SafeTensorsIndex {
        metadata: raw.metadata,
        weight_map: raw.weight_map,
    })
}

#[derive(Debug, Deserialize)]
struct RawIndex {
    #[serde(default)]
    metadata: BTreeMap<String, Value>,
    weight_map: BTreeMap<String, String>,
}

fn is_safe_shard_name(name: &str) -> bool {
    let path = Path::new(name);
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && path.file_name().and_then(|value| value.to_str()) == Some(name)
        && name != "."
        && name != ".."
}

pub fn load_text_selection(
    model_dir: &Path,
    index: SafeTensorsIndex,
) -> Result<TextTensorSelection, SafetensorError> {
    let shard_names: BTreeSet<String> = index.weight_map.values().cloned().collect();
    let mut shards = BTreeMap::new();
    for shard_name in shard_names {
        let path = model_dir.join(&shard_name);
        shards.insert(shard_name, read_shard_header(&path)?);
    }
    let mut tensors = BTreeMap::new();
    let mut tensor_shards = BTreeMap::new();
    let mut excluded_vision = Vec::new();
    let mut all_bytes = 0_u64;
    let mut text_bytes = 0_u64;
    for (shard_name, shard) in &shards {
        for (name, tensor) in &shard.tensors {
            let mapped_shard = index.weight_map.get(name).ok_or_else(|| {
                SafetensorError::Metadata(format!("tensor {name} is missing from weight_map"))
            })?;
            if mapped_shard != shard_name {
                return Err(SafetensorError::Metadata(format!(
                    "tensor {name} is mapped to {mapped_shard}, found in {shard_name}"
                )));
            }
            all_bytes = all_bytes.checked_add(tensor.byte_len()).ok_or_else(|| {
                SafetensorError::Metadata("tensor byte total overflows".to_string())
            })?;
            if is_vision_tensor_name(name) {
                excluded_vision.push(name.clone());
            } else {
                text_bytes = text_bytes.checked_add(tensor.byte_len()).ok_or_else(|| {
                    SafetensorError::Metadata("text tensor byte total overflows".to_string())
                })?;
                tensors.insert(name.clone(), tensor.clone());
                tensor_shards.insert(name.clone(), shard_name.clone());
            }
        }
    }
    for name in index.weight_map.keys() {
        let shard_name = &index.weight_map[name];
        let shard = shards.get(shard_name).ok_or_else(|| {
            SafetensorError::Metadata(format!(
                "tensor {name} references missing shard {shard_name}"
            ))
        })?;
        if !shard.tensors.contains_key(name) {
            return Err(SafetensorError::Metadata(format!(
                "index tensor {name} is absent from {shard_name}"
            )));
        }
    }
    if let Some(total_size) = index.total_size()
        && total_size != all_bytes
    {
        return Err(SafetensorError::Metadata(format!(
            "index total_size {total_size} does not match tensor bytes {all_bytes}"
        )));
    }
    if tensors.is_empty() {
        return Err(SafetensorError::Metadata(
            "index contains no text tensors".to_string(),
        ));
    }
    Ok(TextTensorSelection {
        index,
        shards,
        tensors,
        tensor_shards,
        excluded_vision,
        all_bytes,
        text_bytes,
    })
}

pub fn is_vision_tensor_name(name: &str) -> bool {
    [
        "model.vision_tower.",
        "model.embed_vision.",
        "vision_tower.",
        "embed_vision.",
        "model.vision_model.",
        "vision_model.",
        "model.visual.",
        "visual.",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
}

pub fn validate_quantization_metadata(
    quantization: &QuantizationConfig,
    selection: &TextTensorSelection,
) -> Result<(), SafetensorError> {
    for (module, storage) in &quantization.tensor_storage {
        if is_vision_tensor_name(module) {
            continue;
        }
        validate_storage(module, storage, quantization, selection)?;
    }
    Ok(())
}

fn validate_storage(
    module: &str,
    storage: &TensorStorage,
    quantization: &QuantizationConfig,
    selection: &TextTensorSelection,
) -> Result<(), SafetensorError> {
    for (name, metadata) in &storage.stored_tensors {
        let tensor = selection.tensors.get(name).ok_or_else(|| {
            SafetensorError::Metadata(format!(
                "quantization references missing text tensor {name}"
            ))
        })?;
        let shape_matches = tensor.shape == metadata.shape
            || (storage.layout.as_deref().or(quantization.layout.as_deref()) == Some("colmajor")
                && tensor.shape.len() == 3
                && metadata.shape.len() == 3
                && tensor.shape[0] == metadata.shape[1]
                && tensor.shape[1] == metadata.shape[0]
                && tensor.shape[2] == metadata.shape[2]);
        if !shape_matches {
            return Err(SafetensorError::Metadata(format!(
                "quantization shape mismatch for {name}"
            )));
        }
        if tensor.byte_len() != metadata.n_bytes {
            return Err(SafetensorError::Metadata(format!(
                "quantization byte count mismatch for {name}"
            )));
        }
        let dtype = DType::from_torch_name(&metadata.dtype).map_err(|message| {
            SafetensorError::Metadata(format!("quantization dtype for {name}: {message}"))
        })?;
        if dtype != tensor.dtype {
            return Err(SafetensorError::Metadata(format!(
                "quantization dtype mismatch for {name}"
            )));
        }
    }
    if storage.quant_format.as_deref() != Some("exl3") {
        return Ok(());
    }
    let bits = storage.bits_per_weight.ok_or_else(|| {
        SafetensorError::Metadata(format!("missing bits_per_weight for {module}"))
    })?;
    if bits.fract() != 0.0 || !(1.0..=8.0).contains(&bits) {
        return Err(SafetensorError::Metadata(format!(
            "unsupported EXL3 bitrate {bits} for {module}"
        )));
    }
    let codebook = storage
        .codebook
        .as_deref()
        .unwrap_or(&quantization.codebook);
    let codebook = Exl3Codebook::parse(codebook)
        .map_err(|error| SafetensorError::Metadata(error.to_string()))?;
    if codebook == Exl3Codebook::Mcg && storage.mcg_multiplier != Some(MCG_MULTIPLIER) {
        return Err(SafetensorError::Metadata(format!(
            "mcg multiplier mismatch for {module}"
        )));
    }
    if codebook == Exl3Codebook::Mul1 && storage.mul1_multiplier != Some(MUL1_MULTIPLIER) {
        return Err(SafetensorError::Metadata(format!(
            "mul1 multiplier mismatch for {module}"
        )));
    }
    let trellis_name = format!("{module}.trellis");
    let trellis = selection
        .tensors
        .get(&trellis_name)
        .ok_or_else(|| SafetensorError::Metadata(format!("missing text tensor {trellis_name}")))?;
    if trellis.dtype != DType::I16 || trellis.shape.len() != 3 {
        return Err(SafetensorError::Metadata(format!(
            "invalid EXL3 trellis tensor {trellis_name}"
        )));
    }
    for sign_name in [format!("{module}.su"), format!("{module}.suh")] {
        if let Some(sign) = selection.tensors.get(&sign_name)
            && sign.dtype != DType::F16
        {
            return Err(SafetensorError::Metadata(format!(
                "invalid EXL3 input sign tensor {sign_name}"
            )));
        }
    }
    for sign_name in [format!("{module}.sv"), format!("{module}.svh")] {
        if let Some(sign) = selection.tensors.get(&sign_name)
            && sign.dtype != DType::F16
        {
            return Err(SafetensorError::Metadata(format!(
                "invalid EXL3 output sign tensor {sign_name}"
            )));
        }
    }
    if codebook == Exl3Codebook::Mcg {
        let mcg_name = format!("{module}.mcg");
        let mcg = selection
            .tensors
            .get(&mcg_name)
            .ok_or_else(|| SafetensorError::Metadata(format!("missing text tensor {mcg_name}")))?;
        if mcg.dtype != DType::I32
            || !(mcg.shape.is_empty() || mcg.shape.len() == 1 && mcg.shape[0] == 1)
        {
            return Err(SafetensorError::Metadata(format!(
                "invalid EXL3 mcg tensor {mcg_name}"
            )));
        }
    }
    for (suffix, expected) in [
        ("mcg", Some(MCG_MULTIPLIER)),
        ("mul1", Some(MUL1_MULTIPLIER)),
    ] {
        let name = format!("{module}.{suffix}");
        let present = selection.tensors.contains_key(&name);
        let required = match codebook {
            Exl3Codebook::Mcg => suffix == "mcg",
            Exl3Codebook::Mul1 => suffix == "mul1",
            Exl3Codebook::Plain => false,
        };
        if present != required {
            return Err(SafetensorError::Metadata(format!(
                "conflicting or missing {suffix} marker for {module}"
            )));
        }
        if present {
            validate_codebook_marker(selection, &name, expected.unwrap())?;
        }
    }
    Ok(())
}

fn read_i32_marker(selection: &TextTensorSelection, name: &str) -> Result<u32, SafetensorError> {
    let shard_name = selection
        .tensor_shards
        .get(name)
        .ok_or_else(|| SafetensorError::Metadata(format!("missing shard mapping for {name}")))?;
    let shard = selection
        .shards
        .get(shard_name)
        .ok_or_else(|| SafetensorError::Metadata(format!("missing shard {shard_name}")))?;
    let range = shard
        .absolute_range(name)
        .ok_or_else(|| SafetensorError::Metadata(format!("missing marker range for {name}")))?;
    if range.1.checked_sub(range.0) != Some(4) {
        return Err(SafetensorError::Metadata(format!(
            "marker must be one int32 for {name}"
        )));
    }
    let mut file = File::open(&shard.path).map_err(|source| SafetensorError::Io {
        path: shard.path.clone(),
        source,
    })?;
    file.seek(std::io::SeekFrom::Start(range.0))
        .map_err(|source| SafetensorError::Io {
            path: shard.path.clone(),
            source,
        })?;
    let mut bytes = [0u8; 4];
    file.read_exact(&mut bytes)
        .map_err(|source| SafetensorError::Io {
            path: shard.path.clone(),
            source,
        })?;
    Ok(u32::from_le_bytes(bytes))
}

fn validate_codebook_marker(
    selection: &TextTensorSelection,
    name: &str,
    expected: u32,
) -> Result<(), SafetensorError> {
    if read_i32_marker(selection, name)? != expected {
        return Err(SafetensorError::Metadata(format!(
            "invalid codebook marker value for {name}"
        )));
    }
    Ok(())
}

pub fn validate_text_graph_tensors(
    config: &Gemma4Config,
    quantization: &QuantizationConfig,
    selection: &TextTensorSelection,
) -> Result<(), SafetensorError> {
    let mut expected = BTreeSet::new();
    let mut allowed_modules: BTreeSet<String> = BTreeSet::new();
    let mut expected_quant_modules = BTreeSet::new();

    expect_plain_tensor(
        selection,
        &mut expected,
        "model.language_model.embed_tokens.weight",
        &[config.vocab_size, config.hidden_size],
        DType::BF16,
    )?;
    expect_plain_tensor(
        selection,
        &mut expected,
        "model.language_model.norm.weight",
        &[config.hidden_size],
        DType::BF16,
    )?;
    allowed_modules.insert("model.language_model.embed_tokens".to_string());
    allowed_modules.insert("model.language_model.norm".to_string());

    for (index, kind) in config.layer_types.iter().enumerate() {
        let prefix = format!("model.language_model.layers.{index}");
        let head_dim = if kind.is_full() {
            config.global_head_dim
        } else {
            config.head_dim
        };
        for (suffix, shape) in [
            ("input_layernorm.weight", vec![config.hidden_size]),
            ("self_attn.q_norm.weight", vec![head_dim]),
            ("self_attn.k_norm.weight", vec![head_dim]),
            ("post_attention_layernorm.weight", vec![config.hidden_size]),
            ("pre_feedforward_layernorm.weight", vec![config.hidden_size]),
            (
                "post_feedforward_layernorm.weight",
                vec![config.hidden_size],
            ),
            ("layer_scalar", vec![1]),
        ] {
            expect_plain_tensor(
                selection,
                &mut expected,
                &format!("{prefix}.{suffix}"),
                &shape,
                DType::BF16,
            )?;
        }
        allowed_modules.insert(format!("{prefix}.input_layernorm"));
        allowed_modules.insert(format!("{prefix}.self_attn.q_norm"));
        allowed_modules.insert(format!("{prefix}.self_attn.k_norm"));
        allowed_modules.insert(format!("{prefix}.self_attn.v_norm"));
        allowed_modules.insert(format!("{prefix}.post_attention_layernorm"));
        allowed_modules.insert(format!("{prefix}.pre_feedforward_layernorm"));
        allowed_modules.insert(format!("{prefix}.post_feedforward_layernorm"));
        for linear in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.up_proj",
            "mlp.gate_proj",
            "mlp.down_proj",
        ] {
            if linear == "self_attn.v_proj" && kind.is_full() {
                continue;
            }
            let module = format!("{prefix}.{linear}");
            let storage = quantization.tensor_storage.get(&module).ok_or_else(|| {
                SafetensorError::Metadata(format!("missing quantization storage {module}"))
            })?;
            if storage.quant_format.as_deref() != Some("exl3") {
                return Err(SafetensorError::Metadata(format!(
                    "missing EXL3 storage for {module}"
                )));
            }
            expected_quant_modules.insert(module.clone());
            allowed_modules.insert(module.clone());
            add_quantized_tensor_names(selection, &mut expected, &module, storage)?;
            validate_linear_geometry(config, quantization, &module, storage, selection)?;
        }
    }

    let head_module = "lm_head";
    let head_storage = quantization
        .tensor_storage
        .get(head_module)
        .ok_or_else(|| SafetensorError::Metadata("missing lm_head storage".to_string()))?;
    if head_storage.quant_format.as_deref() != Some("exl3") {
        return Err(SafetensorError::Metadata("lm_head is not EXL3".to_string()));
    }
    expected_quant_modules.insert(head_module.to_string());
    allowed_modules.insert(head_module.to_string());
    add_quantized_tensor_names(selection, &mut expected, head_module, head_storage)?;
    validate_linear_geometry(config, quantization, head_module, head_storage, selection)?;

    for module in quantization.tensor_storage.keys() {
        if !allowed_modules.contains(module) {
            return Err(SafetensorError::Metadata(format!(
                "unexpected quantization module {module}"
            )));
        }
    }
    for module in expected_quant_modules {
        if !quantization.tensor_storage.contains_key(&module) {
            return Err(SafetensorError::Metadata(format!(
                "expected quantization module {module} is missing"
            )));
        }
    }
    for name in selection.tensors.keys() {
        if !expected.contains(name) {
            return Err(SafetensorError::Metadata(format!(
                "unexpected text tensor {name}"
            )));
        }
    }
    Ok(())
}

fn expect_plain_tensor(
    selection: &TextTensorSelection,
    expected: &mut BTreeSet<String>,
    name: &str,
    shape: &[usize],
    dtype: DType,
) -> Result<(), SafetensorError> {
    expected.insert(name.to_string());
    let tensor = selection
        .tensors
        .get(name)
        .ok_or_else(|| SafetensorError::Metadata(format!("missing text tensor {name}")))?;
    if tensor.shape != shape || tensor.dtype != dtype {
        return Err(SafetensorError::Metadata(format!(
            "text tensor shape or dtype mismatch for {name}"
        )));
    }
    Ok(())
}

fn add_quantized_tensor_names(
    selection: &TextTensorSelection,
    expected: &mut BTreeSet<String>,
    module: &str,
    storage: &TensorStorage,
) -> Result<(), SafetensorError> {
    let input_sign = if storage
        .stored_tensors
        .contains_key(&format!("{module}.suh"))
    {
        "suh"
    } else if storage.stored_tensors.contains_key(&format!("{module}.su")) {
        "su"
    } else {
        return Err(SafetensorError::Metadata(format!(
            "missing input sign tensor for {module}"
        )));
    };
    let output_sign = if storage
        .stored_tensors
        .contains_key(&format!("{module}.svh"))
    {
        "svh"
    } else if storage.stored_tensors.contains_key(&format!("{module}.sv")) {
        "sv"
    } else {
        return Err(SafetensorError::Metadata(format!(
            "missing output sign tensor for {module}"
        )));
    };
    for suffix in [input_sign, output_sign, "trellis"] {
        let name = format!("{module}.{suffix}");
        if !selection.tensors.contains_key(&name) {
            return Err(SafetensorError::Metadata(format!(
                "missing quantized text tensor {name}"
            )));
        }
        expected.insert(name);
    }
    for suffix in ["mcg", "mul1"] {
        if storage
            .stored_tensors
            .contains_key(&format!("{module}.{suffix}"))
        {
            let name = format!("{module}.{suffix}");
            if !selection.tensors.contains_key(&name) {
                return Err(SafetensorError::Metadata(format!(
                    "missing quantized text tensor {name}"
                )));
            }
            expected.insert(name);
        }
    }
    Ok(())
}

fn validate_linear_geometry(
    config: &Gemma4Config,
    quantization: &QuantizationConfig,
    module: &str,
    storage: &TensorStorage,
    selection: &TextTensorSelection,
) -> Result<(), SafetensorError> {
    let (input, output, _) = linear_dimensions(config, quantization, module).ok_or_else(|| {
        SafetensorError::Metadata(format!("cannot determine dimensions for {module}"))
    })?;
    let bits = storage.bits_per_weight.unwrap_or(quantization.bits as f64);
    if input == 0 || output == 0 || !input.is_multiple_of(16) || !output.is_multiple_of(16) {
        return Err(SafetensorError::Metadata(format!(
            "linear dimensions are not tile-aligned for {module}"
        )));
    }
    let input_sign = if storage
        .stored_tensors
        .contains_key(&format!("{module}.suh"))
    {
        "suh"
    } else {
        "su"
    };
    let output_sign = if storage
        .stored_tensors
        .contains_key(&format!("{module}.svh"))
    {
        "svh"
    } else {
        "sv"
    };
    for (suffix, length) in [(input_sign, input), (output_sign, output)] {
        let name = format!("{module}.{suffix}");
        let tensor = selection
            .tensors
            .get(&name)
            .ok_or_else(|| SafetensorError::Metadata(format!("missing sign tensor {name}")))?;
        let valid_shape = if suffix.ends_with('h') {
            tensor.shape == [length]
        } else {
            tensor.shape.len() == 1 && tensor.shape[0].checked_mul(16) == Some(length)
        };
        if !valid_shape || tensor.dtype != DType::F16 {
            return Err(SafetensorError::Metadata(format!(
                "sign tensor shape mismatch for {name}"
            )));
        }
    }
    if input_sign == "suh" {
        expect_plain_tensor(
            selection,
            &mut BTreeSet::new(),
            &format!("{module}.suh"),
            &[input],
            DType::F16,
        )?;
    }
    if output_sign == "svh" {
        expect_plain_tensor(
            selection,
            &mut BTreeSet::new(),
            &format!("{module}.svh"),
            &[output],
            DType::F16,
        )?;
    }
    let trellis = selection
        .tensors
        .get(&format!("{module}.trellis"))
        .ok_or_else(|| SafetensorError::Metadata(format!("missing trellis for {module}")))?;
    if bits.fract() == 0.0 {
        let packed_width = (bits as usize * 256) / 16;
        let expected_shape = if storage.layout.as_deref().or(quantization.layout.as_deref())
            == Some("colmajor")
            && module != "lm_head"
        {
            vec![output / 16, input / 16, packed_width]
        } else {
            vec![input / 16, output / 16, packed_width]
        };
        if trellis.shape != expected_shape {
            return Err(SafetensorError::Metadata(format!(
                "trellis shape mismatch for {module}"
            )));
        }
    }
    Ok(())
}

fn linear_dimensions(
    config: &Gemma4Config,
    quantization: &QuantizationConfig,
    module: &str,
) -> Option<(usize, usize, f64)> {
    if module == "lm_head" {
        return Some((
            config.hidden_size,
            config.vocab_size,
            quantization.head_bits as f64,
        ));
    }
    let rest = module.strip_prefix("model.language_model.layers.")?;
    let (layer_text, suffix) = rest.split_once('.')?;
    let layer = layer_text.parse::<usize>().ok()?;
    let kind = *config.layer_types.get(layer)?;
    let head_dim = if kind.is_full() {
        config.global_head_dim
    } else {
        config.head_dim
    };
    let kv_heads = if kind.is_full() {
        config.num_global_key_value_heads
    } else {
        config.num_key_value_heads
    };
    let dimensions = match suffix {
        "self_attn.q_proj" => (config.hidden_size, config.num_attention_heads * head_dim),
        "self_attn.k_proj" | "self_attn.v_proj" => (config.hidden_size, kv_heads * head_dim),
        "self_attn.o_proj" => (config.num_attention_heads * head_dim, config.hidden_size),
        "mlp.up_proj" | "mlp.gate_proj" => (config.hidden_size, config.intermediate_size),
        "mlp.down_proj" => (config.intermediate_size, config.hidden_size),
        _ => return None,
    };
    Some((dimensions.0, dimensions.1, quantization.bits as f64))
}

pub fn inspect_model_dir(model_dir: &Path) -> Result<CheckpointMetadata, MetadataError> {
    let quantization = load_quantization_config(&model_dir.join("quantization_config.json"))?;
    let repack_manifest = if requires_column_major_manifest(&quantization) {
        Some(preflight_column_major_manifest(
            model_dir,
            &FormatDescriptor {
                bits: 4,
                codebook: quantization.codebook.clone(),
                layout: "colmajor".into(),
            },
        )?)
    } else {
        None
    };
    let config = load_config(&model_dir.join("config.json"))?;
    config.validate_current_checkpoint()?;
    let generation = load_generation_config(&model_dir.join("generation_config.json"))?;
    config.validate_quantization_summary(&quantization)?;
    let index = read_index(&model_dir.join("model.safetensors.index.json"))?;
    let selection = load_text_selection(model_dir, index)?;
    validate_quantization_metadata(&quantization, &selection)?;
    validate_text_graph_tensors(&config, &quantization, &selection)?;
    if let Some(manifest) = &repack_manifest {
        verify_manifest_tensor_records(model_dir, manifest, &quantization, &selection)?;
        verify_manifest_probes(model_dir, manifest, &selection)?;
    }
    Ok(CheckpointMetadata {
        config,
        generation,
        quantization,
        selection,
    })
}

const REGENERATION_COMMAND: &str = "./target/release/repack_model \"$HOME/.kaplumba/models/Gxma-4-bit-split\" \"$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-new\"";

fn is_manifest_transformed_trellis(name: &str) -> bool {
    name.ends_with(".trellis") && !name.ends_with("lm_head.trellis") && !is_vision_tensor_name(name)
}

fn requires_column_major_manifest(quantization: &QuantizationConfig) -> bool {
    quantization.bits == 4.0
        && (quantization.layout.as_deref() == Some("colmajor")
            || quantization
                .tensor_storage
                .values()
                .any(|storage| storage.layout.as_deref() == Some("colmajor")))
}

fn manifest_error(model_dir: &Path, message: impl Into<String>) -> SafetensorError {
    SafetensorError::Invalid {
        path: model_dir.join(MANIFEST_FILE),
        message: format!(
            "{}; regenerate with: {REGENERATION_COMMAND}",
            message.into()
        ),
    }
}

fn preflight_column_major_manifest(
    model_dir: &Path,
    expected_format: &FormatDescriptor,
) -> Result<RepackManifest, SafetensorError> {
    let manifest_path = model_dir.join(MANIFEST_FILE);
    if !manifest_path.is_file() {
        return Err(manifest_error(
            model_dir,
            "required 4 bpw column-major repack manifest is missing",
        ));
    }
    let verification_started = std::time::Instant::now();
    let verified = repack_manifest::load_and_verify_with_cache_progress(model_dir, |phase| {
        match phase {
            repack_manifest::VerificationPhase::FullHash => eprintln!(
                "checkpoint verification: hashing all payload files (cache miss or changed identity)"
            ),
            repack_manifest::VerificationPhase::CacheHit => eprintln!(
                "checkpoint verification: cached digests accepted after file identity check"
            ),
        }
    })
    .map_err(|error| {
        eprintln!(
            "checkpoint verification failed after {:.2}s",
            verification_started.elapsed().as_secs_f64()
        );
        manifest_error(model_dir, error.to_string())
    })?;
    eprintln!(
        "{}",
        format_checkpoint_verification_summary(
            verified.cache_hit,
            verified.bytes_hashed,
            verification_started.elapsed()
        )
    );
    let manifest = verified.manifest;
    verify_manifest_descriptor(model_dir, &manifest, expected_format)?;
    Ok(manifest)
}

fn format_checkpoint_verification_summary(
    cache_hit: bool,
    bytes_hashed: u64,
    elapsed: std::time::Duration,
) -> String {
    let mode = if cache_hit {
        "metadata cache hit"
    } else {
        "full BLAKE3 hash"
    };
    format!(
        "checkpoint verification complete: {mode}, hashed {bytes_hashed} payload bytes in {:.2}s",
        elapsed.as_secs_f64()
    )
}

fn verify_manifest_descriptor(
    model_dir: &Path,
    manifest: &RepackManifest,
    expected: &FormatDescriptor,
) -> Result<(), SafetensorError> {
    let observed = &manifest.destination_format;
    if observed != expected {
        return Err(manifest_error(
            model_dir,
            format!("checkpoint descriptor mismatch: expected {expected:?}, observed {observed:?}"),
        ));
    }
    let expected_source = FormatDescriptor {
        bits: expected.bits,
        codebook: expected.codebook.clone(),
        layout: "rowmajor".into(),
    };
    if manifest.source_format != expected_source {
        return Err(manifest_error(
            model_dir,
            format!(
                "manifest source descriptor mismatch: expected {expected_source:?}, observed {:?}",
                manifest.source_format
            ),
        ));
    }
    Ok(())
}

fn verify_manifest_tensor_records(
    model_dir: &Path,
    manifest: &RepackManifest,
    quantization: &QuantizationConfig,
    selection: &TextTensorSelection,
) -> Result<(), SafetensorError> {
    let records: BTreeMap<&str, &TensorRelationship> = manifest
        .tensors
        .iter()
        .map(|record| (record.name.as_str(), record))
        .collect();
    let observed_count = selection.shards.values().try_fold(0usize, |count, shard| {
        count.checked_add(shard.tensors.len())
    });
    let observed_count = observed_count
        .ok_or_else(|| manifest_error(model_dir, "checkpoint tensor count overflow"))?;
    if records.len() != observed_count || manifest.tensor_count != observed_count as u64 {
        return Err(manifest_error(
            model_dir,
            format!(
                "manifest tensor count mismatch: expected {}, observed {}",
                manifest.tensor_count, observed_count
            ),
        ));
    }
    for (shard_name, shard) in &selection.shards {
        let normalized_shard = repack_manifest::normalized_relative_path(Path::new(shard_name))
            .map_err(|error| manifest_error(model_dir, error.to_string()))?;
        for (name, tensor) in &shard.tensors {
            let record = records.get(name.as_str()).ok_or_else(|| {
                manifest_error(
                    model_dir,
                    format!("manifest has no tensor record for {name}"),
                )
            })?;
            let transformed = is_manifest_transformed_trellis(name);
            let expected_transformation = if transformed {
                "tile-grid-transpose"
            } else {
                "copy"
            };
            let expected_source_shape = if transformed && tensor.shape.len() == 3 {
                vec![tensor.shape[1], tensor.shape[0], tensor.shape[2]]
            } else {
                tensor.shape.clone()
            };
            let module = name.strip_suffix(".trellis").unwrap_or(name);
            let descriptor = quantization
                .tensor_storage
                .get(module)
                .map(|storage| {
                    storage
                        .descriptor(
                            module,
                            Exl3Codebook::parse(&quantization.codebook)
                                .map_err(|error| error.to_string())?,
                            quantization.layout.as_deref(),
                        )
                        .map_err(|error| error.to_string())
                })
                .transpose()
                .map_err(|message| manifest_error(model_dir, message))?;
            let expected_rate = descriptor.map(|descriptor| descriptor.rate);
            let expected_codebook =
                descriptor.map(|descriptor| descriptor.codebook.canonical_name());
            let expected_layout = descriptor.map(|descriptor| match descriptor.layout {
                Exl3Layout::RowMajor => "rowmajor",
                Exl3Layout::ColMajor => "colmajor",
            });
            let expected = (
                normalized_shard.as_str(),
                tensor.start,
                tensor.byte_len(),
                format!("{:?}", tensor.dtype),
                tensor.shape.as_slice(),
                expected_source_shape.as_slice(),
                expected_transformation,
                expected_rate,
                expected_codebook,
                expected_layout,
            );
            let observed = (
                record.destination_shard.as_str(),
                record.destination_start,
                record.byte_len,
                record.dtype.clone(),
                record.destination_shape.as_slice(),
                record.source_shape.as_slice(),
                record.transformation.as_str(),
                record.rate,
                record.codebook.as_deref(),
                record.layout.as_deref(),
            );
            if expected != observed {
                return Err(manifest_error(
                    model_dir,
                    format!(
                        "tensor identity mismatch for {name}: expected {expected:?}, observed {observed:?}"
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn manifest_probe_indices(manifest_digest: &str, tensor_count: usize) -> Vec<usize> {
    let probe_count = tensor_count.min(8);
    let seed = blake3::hash(manifest_digest.as_bytes());
    let mut probes = BTreeSet::new();
    let mut counter = 0u64;
    while probes.len() < probe_count {
        let mut hasher = blake3::Hasher::new();
        hasher.update(seed.as_bytes());
        hasher.update(&counter.to_le_bytes());
        let digest = hasher.finalize();
        let mut prefix = [0u8; 8];
        prefix.copy_from_slice(&digest.as_bytes()[..8]);
        probes.insert((u64::from_le_bytes(prefix) % tensor_count as u64) as usize);
        counter = counter.wrapping_add(1);
    }
    probes.into_iter().collect()
}

fn verify_manifest_probes(
    model_dir: &Path,
    manifest: &RepackManifest,
    selection: &TextTensorSelection,
) -> Result<(), SafetensorError> {
    if manifest.tensors.is_empty() {
        return Ok(());
    }
    let sidecar = std::fs::read_to_string(model_dir.join(repack_manifest::MANIFEST_DIGEST_FILE))
        .map_err(|error| manifest_error(model_dir, error.to_string()))?;
    let probes = manifest_probe_indices(sidecar.trim(), manifest.tensors.len());
    for index in probes {
        let record = &manifest.tensors[index];
        let shard = selection
            .shards
            .get(&record.destination_shard)
            .ok_or_else(|| {
                manifest_error(
                    model_dir,
                    format!(
                        "probe tensor {} references missing shard {}",
                        record.name, record.destination_shard
                    ),
                )
            })?;
        let tensor = shard.tensors.get(&record.name).ok_or_else(|| {
            manifest_error(
                model_dir,
                format!("probe tensor {} is missing", record.name),
            )
        })?;
        let (start, end) = shard.absolute_range(&record.name).ok_or_else(|| {
            manifest_error(
                model_dir,
                format!("probe range is invalid for {}", record.name),
            )
        })?;
        let observed = repack_manifest::hash_file_range(
            &model_dir.join(&record.destination_shard),
            start,
            end - start,
        )
        .map_err(|error| manifest_error(model_dir, error.to_string()))?;
        if observed != record.destination_blake3 {
            return Err(manifest_error(
                model_dir,
                format!(
                    "tensor probe mismatch for {}: expected {}, observed {}",
                    record.name, record.destination_blake3, observed
                ),
            ));
        }
        if tensor.byte_len() != record.byte_len {
            return Err(manifest_error(
                model_dir,
                format!("tensor probe range length mismatch for {}", record.name),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use serde_json::json;

    use super::*;
    use crate::config::LayerKind;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn formats_full_hash_and_cache_hit_verification_summaries() {
        let elapsed = std::time::Duration::from_millis(1250);
        assert_eq!(
            format_checkpoint_verification_summary(false, 20_000_000_000, elapsed),
            "checkpoint verification complete: full BLAKE3 hash, hashed 20000000000 payload bytes in 1.25s"
        );
        assert_eq!(
            format_checkpoint_verification_summary(true, 0, elapsed),
            "checkpoint verification complete: metadata cache hit, hashed 0 payload bytes in 1.25s"
        );
    }

    fn temp_dir(name: &str) -> PathBuf {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("kaplumba-{name}-{}-{id}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn write_shard(path: &Path, entries: Vec<(&str, DType, Vec<usize>, Vec<u8>)>) {
        let mut payload = Vec::new();
        let mut header = serde_json::Map::new();
        for (name, dtype, shape, bytes) in entries {
            let start = payload.len() as u64;
            payload.extend_from_slice(&bytes);
            let end = payload.len() as u64;
            header.insert(
                name.to_string(),
                json!({
                    "dtype": match dtype {
                        DType::F32 => "F32",
                        DType::F16 => "F16",
                        DType::BF16 => "BF16",
                        DType::U16 => "U16",
                        DType::I16 => "I16",
                        DType::I32 => "I32",
                        other => panic!("unsupported test dtype {other:?}"),
                    },
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = fs::File::create(path).unwrap();
        use std::io::Write;
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&payload).unwrap();
    }

    fn write_column_major_fixture(dir: &Path) -> (TextTensorSelection, QuantizationConfig) {
        let tensor_name = "model.language_model.layers.0.q_proj.trellis";
        let shard_path = dir.join("model.safetensors");
        let payload: Vec<u8> = (0..192).map(|index| index as u8).collect();
        write_shard(
            &shard_path,
            vec![(tensor_name, DType::U16, vec![3, 2, 16], payload)],
        );
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({
                "metadata": {"total_size": 192},
                "weight_map": {tensor_name: "model.safetensors"}
            }))
            .unwrap(),
        )
        .unwrap();
        let selection = load_text_selection(
            dir,
            read_index(&dir.join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        let signs = BTreeMap::from([
            (
                "model.language_model.layers.0.q_proj.su".to_owned(),
                crate::config::StoredTensorInfo {
                    shape: vec![1],
                    n_bytes: 2,
                    dtype: "U16".into(),
                },
            ),
            (
                "model.language_model.layers.0.q_proj.sv".to_owned(),
                crate::config::StoredTensorInfo {
                    shape: vec![1],
                    n_bytes: 2,
                    dtype: "U16".into(),
                },
            ),
        ]);
        let quantization = QuantizationConfig {
            quant_method: "exl3".into(),
            version: "test".into(),
            bits: 4.0,
            head_bits: 8,
            calibration: crate::config::CalibrationConfig { rows: 1, cols: 1 },
            out_scales: "always".into(),
            codebook: "mcg".into(),
            layout: Some("colmajor".into()),
            tensor_storage: BTreeMap::from([(
                "model.language_model.layers.0.q_proj".into(),
                crate::config::TensorStorage {
                    stored_tensors: signs,
                    quant_format: Some("exl3".into()),
                    bits_per_weight: Some(4.0),
                    mcg_multiplier: None,
                    mul1_multiplier: None,
                    codebook: Some("mcg".into()),
                    layout: Some("colmajor".into()),
                    extra: BTreeMap::new(),
                },
            )]),
            extra: BTreeMap::new(),
        };
        (selection, quantization)
    }

    fn write_column_major_manifest(dir: &Path) -> (TextTensorSelection, QuantizationConfig) {
        let (selection, quantization) = write_column_major_fixture(dir);
        let tensor_name = "model.language_model.layers.0.q_proj.trellis";
        let shard = &selection.shards["model.safetensors"];
        let tensor = &shard.tensors[tensor_name];
        let (start, end) = shard.absolute_range(tensor_name).unwrap();
        let files = repack_manifest::inventory_files(dir).unwrap();
        let total_bytes = files.iter().map(|file| file.size_bytes).sum();
        let tensor_digest =
            repack_manifest::hash_file_range(&dir.join("model.safetensors"), start, end - start)
                .unwrap();
        let mut totals = BTreeMap::new();
        for key in ["layer", "transformed"] {
            totals.insert(
                key.into(),
                crate::repack_manifest::TensorTotals {
                    tensors: 1,
                    bytes: 192,
                },
            );
        }
        let manifest = RepackManifest {
            schema_major: crate::repack_manifest::MANIFEST_MAJOR,
            schema_minor: crate::repack_manifest::MANIFEST_MINOR,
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
            source_files: files.clone(),
            destination_files: files,
            source_shard_count: 1,
            destination_shard_count: 1,
            tensor_count: 1,
            source_total_bytes: total_bytes,
            destination_total_bytes: total_bytes,
            tensors: vec![TensorRelationship {
                name: tensor_name.into(),
                source_shard: "model.safetensors".into(),
                destination_shard: "model.safetensors".into(),
                source_start: tensor.start,
                destination_start: tensor.start,
                byte_len: tensor.byte_len(),
                dtype: format!("{:?}", tensor.dtype),
                source_shape: vec![2, 3, 16],
                destination_shape: tensor.shape.clone(),
                source_blake3: "0".repeat(64),
                destination_blake3: tensor_digest,
                transformation: "tile-grid-transpose".into(),
                rate: Some(4),
                codebook: Some("mcg".into()),
                layout: Some("colmajor".into()),
                class: "layer".into(),
            }],
            totals,
        };
        repack_manifest::write_manifest(dir, &manifest).unwrap();
        (selection, quantization)
    }

    fn verify_column_major_manifest(
        dir: &Path,
        format: &FormatDescriptor,
        quantization: &QuantizationConfig,
        selection: &TextTensorSelection,
    ) -> Result<(), SafetensorError> {
        let manifest = preflight_column_major_manifest(dir, format)?;
        verify_manifest_tensor_records(dir, &manifest, quantization, selection)?;
        verify_manifest_probes(dir, &manifest, selection)
    }

    fn write_shard_with_offsets(path: &Path, entries: Vec<(&str, DType, Vec<usize>, [u64; 2])>) {
        let payload_len = entries
            .iter()
            .map(|(_, _, _, offsets)| offsets[1])
            .max()
            .unwrap_or(0) as usize;
        let mut header = serde_json::Map::new();
        for (name, dtype, shape, offsets) in entries {
            header.insert(
                name.to_string(),
                json!({
                    "dtype": match dtype {
                        DType::I32 => "I32",
                        other => panic!("unsupported test dtype {other:?}"),
                    },
                    "shape": shape,
                    "data_offsets": offsets
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = fs::File::create(path).unwrap();
        use std::io::Write;
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&vec![0_u8; payload_len]).unwrap();
    }

    #[test]
    fn vision_page_overlap_counts_only_adjacent_shared_pages() {
        let tensor = |name: &str, start, end| TensorInfo {
            name: name.to_string(),
            dtype: DType::U8,
            shape: vec![(end - start) as usize],
            start,
            end,
        };
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.layers.0.weight".into(),
            tensor("model.layers.0.weight", 0, 100),
        );
        tensors.insert(
            "model.vision_tower.weight".into(),
            tensor("model.vision_tower.weight", 100, 200),
        );
        tensors.insert(
            "model.vision_tower.other".into(),
            tensor("model.vision_tower.other", 8192, 8292),
        );
        let shard = ShardHeader {
            path: PathBuf::from("fixture.safetensors"),
            file_size: 12_388,
            header_len: 4088,
            tensors: tensors.clone(),
        };
        let selection = TextTensorSelection {
            index: SafeTensorsIndex {
                metadata: BTreeMap::new(),
                weight_map: BTreeMap::new(),
            },
            shards: BTreeMap::from([("fixture.safetensors".into(), shard)]),
            tensors,
            tensor_shards: BTreeMap::new(),
            excluded_vision: vec![],
            all_bytes: 300,
            text_bytes: 100,
        };
        assert_eq!(
            selection.vision_page_overlap(4096).unwrap(),
            VisionPageOverlap {
                shared_page_count: 1,
                vision_bytes_on_shared_pages: 100,
            }
        );
        assert!(selection.vision_page_overlap(0).is_err());
        assert!(selection.vision_page_overlap(3000).is_err());
    }

    fn base_config(layer_types: Vec<&str>) -> Vec<u8> {
        base_config_with_rates(layer_types, 3.0, 6)
    }

    /// `base_config` with the checkpoint's declared rates, so a test can state
    /// "this export is 4 bpw / 8 bpw head" as data instead of editing a literal
    /// deep inside a large JSON blob.
    fn base_config_with_rates(layer_types: Vec<&str>, bits: f32, head_bits: u8) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "model_type": "gemma4",
            "image_token_id": 1,
            "audio_token_id": 2,
            "video_token_id": 3,
            "text_config": {
                "model_type": "gemma4_text",
                "dtype": "bfloat16",
                "attention_bias": false,
                "attention_k_eq_v": true,
                "enable_moe_block": false,
                "eos_token_id": 1,
                "final_logit_softcapping": 30.0,
                "global_head_dim": 512,
                "head_dim": 256,
                "hidden_activation": "gelu_pytorch_tanh",
                "hidden_size": 5376,
                "hidden_size_per_layer_input": 0,
                "intermediate_size": 21504,
                "layer_types": layer_types,
                "max_position_embeddings": 8192,
                "num_attention_heads": 32,
                "num_global_key_value_heads": 4,
                "num_hidden_layers": 2,
                "num_key_value_heads": 16,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 1000000.0,
                        "rope_type": "proportional"
                    },
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "rope_type": "default"
                    }
                },
                "sliding_window": 1024,
                "tie_word_embeddings": false,
                "use_cache": true,
                "vocab_size": 262144,
                "vocab_size_per_layer_input": 262144,
                "bos_token_id": 2,
                "pad_token_id": 0
            },
            "quantization_config": {
                "quant_method": "exl3",
                "version": "0.0.37",
                "bits": bits,
                "head_bits": head_bits,
                "calibration": {"rows": 250, "cols": 2048},
                "out_scales": "always",
                "codebook": "mcg"
            }
        }))
        .unwrap()
    }

    #[test]
    fn parses_config_and_generation_defaults() {
        let config =
            crate::config::parse_config(&base_config(vec!["sliding_attention", "full_attention"]))
                .unwrap();
        assert_eq!(
            config.layer_types,
            vec![LayerKind::Sliding, LayerKind::Full]
        );
        assert_eq!(config.quantization.head_bits, 6);
        let generation = crate::config::parse_generation_config(
            br#"{"bos_token_id":2,"eos_token_id":[1,106,50],"temperature":1.0,"top_k":64,"top_p":0.95}"#,
        )
        .unwrap();
        assert_eq!(generation.eos_token_ids, vec![1, 106, 50]);
        assert_eq!(generation.top_k, 64);
    }

    #[test]
    fn rejects_layer_count_mismatch() {
        let error = crate::config::parse_config(&base_config(vec!["sliding_attention"]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("layer_types"));
    }

    /// The 60 layer types of the confirmed graph: every sixth layer is
    /// full-attention. `validate_current_checkpoint` checks this exact
    /// pattern, so a test that wants to reach the *rate* gate has to supply all
    /// 60 -- otherwise it fails earlier, on the dimensions, and never exercises
    /// the branch under test.
    fn sixty_layer_types() -> Vec<String> {
        (0..60)
            .map(|index| {
                if index % 6 == 5 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
                .to_string()
            })
            .collect()
    }

    /// A 4 bpw / 8 bpw-head export is a legal EXL3 checkpoint. The gate that used
    /// to reject it was a hardcoded `bits == 3.0 && head_bits == 6` rather than
    /// anything about the data, and both checkpoints in this repository are the
    /// same architecture, so the graph pins must accept both.
    #[test]
    fn accepts_supported_bitrate_pairs_and_all_canonical_codebooks() {
        for (bits, head_bits) in [(3.0f32, 6u8), (4.0, 8), (2.0, 4), (8.0, 8)] {
            let mut value: serde_json::Value = serde_json::from_slice(&base_config_with_rates(
                vec!["sliding_attention"],
                bits,
                head_bits,
            ))
            .unwrap();
            value["text_config"]["layer_types"] = json!(sixty_layer_types());
            value["text_config"]["num_hidden_layers"] = json!(60);
            let config = crate::config::parse_config(&serde_json::to_vec(&value).unwrap())
                .unwrap_or_else(|e| panic!("{bits}/{head_bits} rejected at parse: {e}"));
            assert_eq!(config.quantization.bits, bits);
            assert_eq!(config.quantization.head_bits, head_bits);
            // The gate under test, on a config that satisfies every other pin.
            config.validate_current_checkpoint().unwrap_or_else(|e| {
                panic!("{bits}/{head_bits} failed the current-checkpoint gate: {e}")
            });
        }
    }

    /// All upstream codebook names and the legacy `plain` alias canonicalize at
    /// the metadata boundary. Kernel routing is tested separately.
    #[test]
    fn accepts_all_canonical_codebooks_at_any_supported_rate() {
        for codebook in ["mcg", "mul1", "3inst", "plain"] {
            let mut value: serde_json::Value =
                serde_json::from_slice(&base_config_with_rates(vec!["sliding_attention"], 4.0, 8))
                    .unwrap();
            value["text_config"]["layer_types"] = json!(sixty_layer_types());
            value["text_config"]["num_hidden_layers"] = json!(60);
            value["quantization_config"]["codebook"] = json!(codebook);
            let config = crate::config::parse_config(&serde_json::to_vec(&value).unwrap())
                .unwrap_or_else(|e| panic!("{codebook} parse failed: {e}"));
            config
                .validate_current_checkpoint()
                .unwrap_or_else(|e| panic!("{codebook} rejected: {e}"));
        }
    }

    /// The head bitrate is no longer a constant, so its bound has to be enforced
    /// somewhere: `head_bits = 0` would become `Exl3Rate::Integer(0)`, and
    /// `ishizuki_gemv_pipelines[0]` is a deliberately empty slot.
    #[test]
    fn still_rejects_an_out_of_range_head_bitrate() {
        for head_bits in [0u8, 9] {
            let mut value: serde_json::Value = serde_json::from_slice(&base_config_with_rates(
                vec!["sliding_attention"],
                4.0,
                head_bits,
            ))
            .unwrap();
            value["text_config"]["layer_types"] = json!(sixty_layer_types());
            value["text_config"]["num_hidden_layers"] = json!(60);
            let config = crate::config::parse_config(&serde_json::to_vec(&value).unwrap())
                .unwrap_or_else(|e| panic!("parse should succeed; the gate is later: {e}"));
            let error = config
                .validate_current_checkpoint()
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("head bitrate"),
                "head_bits {head_bits} must be refused, got: {error}"
            );
        }
    }

    /// A non-integer rate has no kernel in this build, and `integer_rate` in
    /// model.rs is what refuses it at load time. Pin that refusal here, on the
    /// function, because it is the only thing standing between a 3.5 bpw export
    /// and a kernel reading the wrong number of words per tile.
    #[test]
    fn refuses_a_fractional_rate_at_load_time() {
        assert!(crate::model::integer_rate_for_test(3.0).is_ok());
        assert!(crate::model::integer_rate_for_test(8.0).is_ok());
        for bad in [3.5f32, 0.0, 9.0, -1.0] {
            assert!(
                crate::model::integer_rate_for_test(bad).is_err(),
                "{bad} must be refused: no kernel exists for a fractional rate"
            );
        }
    }

    #[test]
    fn parses_valid_shard_and_rejects_dtype_mismatch() {
        let dir = temp_dir("shard-valid");
        let path = dir.join("model.safetensors");
        write_shard(&path, vec![("weight", DType::F32, vec![2], vec![0; 8])]);
        let header = read_shard_header(&path).unwrap();
        assert_eq!(header.tensors["weight"].byte_len(), 8);
        let bad_path = dir.join("bad.safetensors");
        write_shard(&bad_path, vec![("weight", DType::F32, vec![2], vec![0; 4])]);
        let error = read_shard_header(&bad_path).unwrap_err().to_string();
        assert!(error.contains("byte size"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn validates_the_payload_of_codebook_marker_tensors() {
        let dir = temp_dir("codebook-marker");
        let shard = dir.join("model.safetensors");
        let name = "model.language_model.layers.0.q_proj.mcg";
        write_shard(
            &shard,
            vec![(
                name,
                DType::I32,
                vec![],
                MCG_MULTIPLIER.to_le_bytes().to_vec(),
            )],
        );
        let index_path = dir.join("model.safetensors.index.json");
        fs::write(
            &index_path,
            serde_json::to_vec(&json!({
                "metadata": {"total_size": 4},
                "weight_map": {"model.language_model.layers.0.q_proj.mcg": "model.safetensors"}
            }))
            .unwrap(),
        )
        .unwrap();
        let selection = load_text_selection(&dir, read_index(&index_path).unwrap()).unwrap();
        validate_codebook_marker(&selection, name, MCG_MULTIPLIER).unwrap();
        let error = validate_codebook_marker(&selection, name, MUL1_MULTIPLIER)
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid codebook marker value"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_overlapping_ranges() {
        let dir = temp_dir("shard-overlap");
        let path = dir.join("model.safetensors");
        write_shard_with_offsets(
            &path,
            vec![
                ("a", DType::I32, vec![1], [0, 4]),
                ("b", DType::I32, vec![1], [2, 6]),
            ],
        );
        let error = read_shard_header(&path).unwrap_err().to_string();
        assert!(error.contains("overlap"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn selects_text_and_excludes_vision() {
        let dir = temp_dir("selection");
        let shard = dir.join("model.safetensors");
        let vision_names = [
            "model.vision_tower.weight",
            "model.embed_vision.weight",
            "vision_tower.weight",
            "embed_vision.weight",
            "model.vision_model.weight",
            "vision_model.weight",
            "model.visual.weight",
            "visual.weight",
        ];
        let mut entries = vec![(
            "model.language_model.norm.weight",
            DType::BF16,
            vec![2],
            vec![0; 4],
        )];
        entries.extend(
            vision_names
                .iter()
                .map(|name| (*name, DType::BF16, vec![2], vec![0; 4])),
        );
        write_shard(&shard, entries);
        let index_path = dir.join("model.safetensors.index.json");
        let mut weight_map =
            BTreeMap::from([("model.language_model.norm.weight", "model.safetensors")]);
        weight_map.extend(vision_names.iter().map(|name| (*name, "model.safetensors")));
        fs::write(
            &index_path,
            serde_json::to_vec(&json!({
                "metadata": {"total_size": (vision_names.len() as u64 + 1) * 4},
                "weight_map": weight_map
            }))
            .unwrap(),
        )
        .unwrap();
        let index = read_index(&index_path).unwrap();
        let selection = load_text_selection(&dir, index).unwrap();
        assert_eq!(selection.tensors.len(), 1);
        assert_eq!(selection.excluded_vision.len(), vision_names.len());
        assert!(vision_names.iter().all(|name| {
            !selection.tensors.contains_key(*name)
                && selection.shard_for(name).is_none()
                && selection.excluded_vision.contains(&(*name).to_owned())
        }));
        assert_eq!(selection.text_bytes, 4);
        assert!(
            selection
                .shard_for("model.language_model.norm.weight")
                .is_some()
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn recognizes_supported_vision_prefixes_only() {
        for name in [
            "model.vision_tower.weight",
            "model.embed_vision.weight",
            "vision_tower.weight",
            "embed_vision.weight",
            "model.vision_model.weight",
            "vision_model.weight",
            "model.visual.weight",
            "visual.weight",
        ] {
            assert!(is_vision_tensor_name(name), "{name}");
        }
        assert!(!is_vision_tensor_name(
            "model.language_model.embed_tokens.weight"
        ));
    }

    #[test]
    fn rejects_missing_index_entry() {
        let dir = temp_dir("selection-missing");
        let shard = dir.join("model.safetensors");
        write_shard(
            &shard,
            vec![(
                "model.language_model.norm.weight",
                DType::BF16,
                vec![2],
                vec![0; 4],
            )],
        );
        let index_path = dir.join("model.safetensors.index.json");
        fs::write(
            &index_path,
            serde_json::to_vec(&json!({
                "metadata": {"total_size": 4},
                "weight_map": {"missing.tensor": "model.safetensors"}
            }))
            .unwrap(),
        )
        .unwrap();
        let error = load_text_selection(&dir, read_index(&index_path).unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.contains("missing from weight_map"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_path_traversal_in_index() {
        let dir = temp_dir("index-path");
        let index_path = dir.join("model.safetensors.index.json");
        fs::write(
            &index_path,
            serde_json::to_vec(&json!({
                "metadata": {"total_size": 0},
                "weight_map": {"tensor": "../outside.safetensors"}
            }))
            .unwrap(),
        )
        .unwrap();
        let error = read_index(&index_path).unwrap_err().to_string();
        assert!(error.contains("invalid weight_map"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_shape_byte_mismatch() {
        let dir = temp_dir("shard-shape");
        let path = dir.join("model.safetensors");
        write_shard(&path, vec![("weight", DType::I32, vec![2], vec![0; 4])]);
        let error = read_shard_header(&path).unwrap_err().to_string();
        assert!(error.contains("byte size"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_index_total_size_mismatch() {
        let dir = temp_dir("selection-size");
        let shard = dir.join("model.safetensors");
        write_shard(
            &shard,
            vec![(
                "model.language_model.norm.weight",
                DType::BF16,
                vec![2],
                vec![0; 4],
            )],
        );
        let index_path = dir.join("model.safetensors.index.json");
        fs::write(
            &index_path,
            serde_json::to_vec(&json!({
                "metadata": {"total_size": 8},
                "weight_map": {"model.language_model.norm.weight": "model.safetensors"}
            }))
            .unwrap(),
        )
        .unwrap();
        let error = load_text_selection(&dir, read_index(&index_path).unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.contains("total_size"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn requires_supported_manifest_for_column_major_four_bit_models() {
        let dir = temp_dir("missing-repack-manifest");
        let (selection, quantization) = write_column_major_fixture(&dir);
        let mut shard = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(dir.join("model.safetensors"))
            .unwrap();
        use std::io::{Seek, SeekFrom, Write};
        shard.seek(SeekFrom::End(-1)).unwrap();
        shard.write_all(&[0xff]).unwrap();
        let error = verify_column_major_manifest(
            &dir,
            &FormatDescriptor {
                bits: 4,
                codebook: "mcg".into(),
                layout: "colmajor".into(),
            },
            &quantization,
            &selection,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("manifest is missing"), "{error}");
        assert!(error.contains(REGENERATION_COMMAND), "{error}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn detects_column_major_manifest_requirement_from_global_or_tensor_layout() {
        let dir = temp_dir("layout-detection");
        let (_, mut quantization) = write_column_major_fixture(&dir);
        assert!(requires_column_major_manifest(&quantization));
        quantization.layout = None;
        assert!(requires_column_major_manifest(&quantization));
        quantization.bits = 3.0;
        assert!(!requires_column_major_manifest(&quantization));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn inspect_rejects_missing_manifest_before_config_or_payload_access() {
        let dir = temp_dir("manifest-before-config");
        let mut base: Value =
            serde_json::from_slice(&base_config_with_rates(vec![], 4.0, 8)).unwrap();
        let mut quantization = base["quantization_config"].clone();
        quantization["layout"] = Value::String("colmajor".into());
        fs::write(
            dir.join("quantization_config.json"),
            serde_json::to_vec(&quantization).unwrap(),
        )
        .unwrap();
        base.as_object_mut().unwrap().remove("quantization_config");
        let error = inspect_model_dir(&dir).unwrap_err().to_string();
        assert!(error.contains("manifest is missing"), "{error}");
        assert!(!dir.join("config.json").exists());
        assert!(!dir.join("model.safetensors").exists());
        assert!(error.contains(REGENERATION_COMMAND), "{error}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn accepts_fully_hashed_manifest_and_deterministic_tensor_probe() {
        let dir = temp_dir("valid-repack-manifest");
        let (selection, quantization) = write_column_major_manifest(&dir);
        verify_column_major_manifest(
            &dir,
            &FormatDescriptor {
                bits: 4,
                codebook: "mcg".into(),
                layout: "colmajor".into(),
            },
            &quantization,
            &selection,
        )
        .unwrap();
        let sidecar =
            fs::read_to_string(dir.join(crate::repack_manifest::MANIFEST_DIGEST_FILE)).unwrap();
        assert_eq!(manifest_probe_indices(sidecar.trim(), 1), vec![0]);
        assert_eq!(manifest_probe_indices(sidecar.trim(), 1), vec![0]);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_stale_checkpoint_file_before_tensor_probes() {
        let dir = temp_dir("stale-repack-manifest");
        let (selection, quantization) = write_column_major_manifest(&dir);
        let mut shard = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(dir.join("model.safetensors"))
            .unwrap();
        use std::io::{Seek, SeekFrom, Write};
        shard.seek(SeekFrom::End(-1)).unwrap();
        shard.write_all(&[0xff]).unwrap();
        let error = verify_column_major_manifest(
            &dir,
            &FormatDescriptor {
                bits: 4,
                codebook: "mcg".into(),
                layout: "colmajor".into(),
            },
            &quantization,
            &selection,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("destination file identity mismatch"),
            "{error}"
        );
        assert!(error.contains("model.safetensors"), "{error}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_manifest_tensor_range_and_probe_digest_mismatches() {
        for corruption in 0..3 {
            let dir = temp_dir("repack-tensor-mismatch");
            let (selection, quantization) = write_column_major_manifest(&dir);
            let path = dir.join(crate::repack_manifest::MANIFEST_FILE);
            let mut manifest: RepackManifest =
                serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            match corruption {
                0 => manifest.tensors[0].destination_start += 1,
                1 => manifest.tensors[0].destination_blake3 = "f".repeat(64),
                _ => manifest.tensors[0].rate = Some(3),
            }
            repack_manifest::write_manifest(&dir, &manifest).unwrap();
            let error = verify_column_major_manifest(
                &dir,
                &FormatDescriptor {
                    bits: 4,
                    codebook: "mcg".into(),
                    layout: "colmajor".into(),
                },
                &quantization,
                &selection,
            )
            .unwrap_err()
            .to_string();
            if corruption == 1 {
                assert!(error.contains("tensor probe mismatch"), "{error}");
            } else {
                assert!(error.contains("tensor identity mismatch"), "{error}");
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn rejects_header_identity_and_descriptor_mismatches_with_regeneration_command() {
        for header_corruption in [true, false] {
            let dir = temp_dir("repack-header-or-layout");
            let (selection, quantization) = write_column_major_manifest(&dir);
            if header_corruption {
                let mut shard = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(dir.join("model.safetensors"))
                    .unwrap();
                use std::io::{Seek, SeekFrom, Write};
                shard.seek(SeekFrom::Start(8)).unwrap();
                shard.write_all(b" ").unwrap();
            } else {
                let path = dir.join(crate::repack_manifest::MANIFEST_FILE);
                let mut manifest: RepackManifest =
                    serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                manifest.destination_format.bits = 8;
                repack_manifest::write_manifest(&dir, &manifest).unwrap();
            }
            let error = verify_column_major_manifest(
                &dir,
                &FormatDescriptor {
                    bits: 4,
                    codebook: "mcg".into(),
                    layout: "colmajor".into(),
                },
                &quantization,
                &selection,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("file identity mismatch") || error.contains("descriptor mismatch"),
                "{error}"
            );
            assert!(error.contains(REGENERATION_COMMAND), "{error}");
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    #[ignore = "requires KAPLUMBA_TEST_MODEL"]
    fn inspects_real_checkpoint() {
        let model_dir = PathBuf::from(
            std::env::var("KAPLUMBA_TEST_MODEL")
                .expect("KAPLUMBA_TEST_MODEL must point to the checkpoint"),
        );
        let metadata = inspect_model_dir(&model_dir).unwrap();
        assert_eq!(metadata.config.num_hidden_layers, 60);
        assert!(metadata.selection.tensors.len() > 1_000);
        assert_eq!(metadata.selection.excluded_vision.len(), 356);
        assert_eq!(metadata.selection.text_bytes, 18_889_725_668);
        assert_eq!(metadata.selection.all_bytes, 20_041_212_740);
        assert_eq!(
            metadata.selection.all_bytes - metadata.selection.text_bytes,
            1_151_487_072
        );
    }

    #[test]
    #[ignore = "requires KAPLUMBA_TEST_MODEL"]
    fn reports_real_vision_page_overlap() {
        let model_dir = PathBuf::from(
            std::env::var("KAPLUMBA_TEST_MODEL")
                .expect("KAPLUMBA_TEST_MODEL must point to the checkpoint"),
        );
        let metadata = inspect_model_dir(&model_dir).unwrap();
        let overlap = metadata
            .selection
            .vision_page_overlap(crate::weights::page_size() as u64)
            .unwrap();
        eprintln!(
            "vision/text shared pages={} vision payload bytes on shared pages={}",
            overlap.shared_page_count, overlap.vision_bytes_on_shared_pages
        );
        assert_eq!(overlap.shared_page_count, 0);
        assert_eq!(overlap.vision_bytes_on_shared_pages, 0);
    }
}
