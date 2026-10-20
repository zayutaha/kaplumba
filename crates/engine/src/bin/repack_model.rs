//! Transactional offline EXL3 row-major to column-major repacker.
use kaplumba_engine::config::{Exl3Codebook, Exl3Layout};
use kaplumba_engine::exl3::{BitRate, Codebook, decode_tile};
use kaplumba_engine::repack_manifest::{
    self, FormatDescriptor, MANIFEST_MAJOR, MANIFEST_MINOR, RepackManifest, TensorRelationship,
    TensorTotals,
};
use kaplumba_engine::safetensors::{inspect_model_dir, is_vision_tensor_name, read_shard_header};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(path)
}

fn owned_temp(dst: &Path) -> Result<PathBuf, String> {
    let name = dst
        .file_name()
        .ok_or("destination must have a directory name")?
        .to_string_lossy();
    Ok(dst.with_file_name(format!(".{name}.kaplumba-repack.tmp")))
}

fn codebook(value: Exl3Codebook) -> Codebook {
    match value {
        Exl3Codebook::Plain => Codebook::Plain,
        Exl3Codebook::Mcg => Codebook::Mcg,
        Exl3Codebook::Mul1 => Codebook::Mul1,
    }
}

fn module_for_tensor(name: &str) -> &str {
    name.strip_suffix(".trellis").unwrap_or(name)
}

fn mark_repacked_layout(value: &mut Value) -> Result<(), String> {
    let root = value
        .as_object_mut()
        .ok_or("quantization config must be an object")?;
    root.insert("layout".into(), json!("colmajor"));

    // Layer trellises are transposed, but the production 8 bpw vocabulary
    // head is copied and its GEMV consumes row-major storage. Make that
    // exception explicit because the checkpoint-wide layout now says colmajor.
    if let Some(head) = root
        .get_mut("tensor_storage")
        .and_then(Value::as_object_mut)
        .and_then(|storage| storage.get_mut("lm_head"))
        .and_then(Value::as_object_mut)
    {
        head.entry("layout").or_insert_with(|| json!("rowmajor"));
    }
    Ok(())
}

fn is_layer_trellis(name: &str) -> bool {
    name.ends_with(".trellis") && !name.ends_with("lm_head.trellis") && !is_vision_tensor_name(name)
}

const TEMP_OWNER: &str = "kaplumba-exl3-repack-v1";
const VERIFY_CHUNK_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct TileGrid {
    tiles_k: usize,
    tiles_n: usize,
    tile_bytes: usize,
}

fn compare_range(
    source: &mut BufReader<File>,
    source_offset: u64,
    destination: &mut BufReader<File>,
    destination_offset: u64,
    len: u64,
    tensor_name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut source_buffer = vec![0; VERIFY_CHUNK_BYTES];
    let mut destination_buffer = vec![0; VERIFY_CHUNK_BYTES];
    let mut compared = 0u64;
    while compared < len {
        let count = usize::try_from((len - compared).min(VERIFY_CHUNK_BYTES as u64))?;
        source.seek(SeekFrom::Start(
            source_offset
                .checked_add(compared)
                .ok_or("source offset overflow")?,
        ))?;
        destination.seek(SeekFrom::Start(
            destination_offset
                .checked_add(compared)
                .ok_or("destination offset overflow")?,
        ))?;
        source.read_exact(&mut source_buffer[..count])?;
        destination.read_exact(&mut destination_buffer[..count])?;
        if let Some(index) = source_buffer[..count]
            .iter()
            .zip(&destination_buffer[..count])
            .position(|(left, right)| left != right)
        {
            return Err(format!(
                "repack verification mismatch for {tensor_name} at relative byte {}",
                compared + index as u64
            )
            .into());
        }
        compared += count as u64;
    }
    Ok(())
}

fn verify_repacked_shard(
    source_path: &Path,
    destination_path: &Path,
    transformed: &BTreeMap<String, TileGrid>,
) -> Result<(), Box<dyn std::error::Error>> {
    let source_header = read_shard_header(source_path)?;
    let destination_header = read_shard_header(destination_path)?;
    if source_header.tensors.len() != destination_header.tensors.len()
        || source_header
            .tensors
            .keys()
            .ne(destination_header.tensors.keys())
    {
        return Err("repack verification tensor names differ".into());
    }
    let mut source = BufReader::new(File::open(source_path)?);
    let mut destination = BufReader::new(File::open(destination_path)?);
    let source_payload = source_header.payload_start();
    let destination_payload = destination_header.payload_start();
    for (name, source_tensor) in &source_header.tensors {
        let destination_tensor = &destination_header.tensors[name];
        if source_tensor.dtype != destination_tensor.dtype {
            return Err(format!("repack verification dtype mismatch for {name}").into());
        }
        let source_offset = source_payload
            .checked_add(source_tensor.start)
            .ok_or("source tensor offset overflow")?;
        let destination_offset = destination_payload
            .checked_add(destination_tensor.start)
            .ok_or("destination tensor offset overflow")?;
        if let Some(grid) = transformed.get(name) {
            if source_tensor.shape.len() != 3
                || destination_tensor.shape
                    != [
                        source_tensor.shape[1],
                        source_tensor.shape[0],
                        source_tensor.shape[2],
                    ]
                || source_tensor.byte_len() != destination_tensor.byte_len()
                || grid.tiles_k != source_tensor.shape[0]
                || grid.tiles_n != source_tensor.shape[1]
                || grid.tile_bytes == 0
                || source_tensor.shape[2].checked_mul(2) != Some(grid.tile_bytes)
            {
                return Err(format!("repack verification geometry mismatch for {name}").into());
            }
            let tile_count = grid
                .tiles_k
                .checked_mul(grid.tiles_n)
                .ok_or("verification tile count overflow")?;
            let expected_bytes = tile_count
                .checked_mul(grid.tile_bytes)
                .ok_or("verification tensor size overflow")?;
            if u64::try_from(expected_bytes)? != source_tensor.byte_len() {
                return Err(
                    format!("repack verification byte geometry mismatch for {name}").into(),
                );
            }
            let mut source_tile = vec![0; grid.tile_bytes];
            let mut destination_tile = vec![0; grid.tile_bytes];
            for tk in 0..grid.tiles_k {
                for tn in 0..grid.tiles_n {
                    let source_index = tk
                        .checked_mul(grid.tiles_n)
                        .and_then(|base| base.checked_add(tn))
                        .ok_or("source tile index overflow")?;
                    let destination_index = tn
                        .checked_mul(grid.tiles_k)
                        .and_then(|base| base.checked_add(tk))
                        .ok_or("destination tile index overflow")?;
                    let source_tile_offset = source_offset
                        .checked_add(u64::try_from(
                            source_index
                                .checked_mul(grid.tile_bytes)
                                .ok_or("source tile byte offset overflow")?,
                        )?)
                        .ok_or("source tile offset overflow")?;
                    let destination_tile_offset = destination_offset
                        .checked_add(u64::try_from(
                            destination_index
                                .checked_mul(grid.tile_bytes)
                                .ok_or("destination tile byte offset overflow")?,
                        )?)
                        .ok_or("destination tile offset overflow")?;
                    source.seek(SeekFrom::Start(source_tile_offset))?;
                    destination.seek(SeekFrom::Start(destination_tile_offset))?;
                    source.read_exact(&mut source_tile)?;
                    destination.read_exact(&mut destination_tile)?;
                    if let Some(index) = source_tile
                        .iter()
                        .zip(&destination_tile)
                        .position(|(left, right)| left != right)
                    {
                        return Err(format!(
                            "repack verification mismatch for {name} at source tile (tk={tk}, tn={tn}), byte {index}"
                        )
                        .into());
                    }
                }
            }
        } else {
            if source_tensor.shape != destination_tensor.shape
                || source_tensor.byte_len() != destination_tensor.byte_len()
            {
                return Err(format!("repack verification shape mismatch for {name}").into());
            }
            compare_range(
                &mut source,
                source_offset,
                &mut destination,
                destination_offset,
                source_tensor.byte_len(),
                name,
            )?;
        }
    }
    if transformed
        .keys()
        .any(|name| !source_header.tensors.contains_key(name))
    {
        return Err("repack verification transform list contains an unknown tensor".into());
    }
    Ok(())
}

fn remove_stale_owned_temp(temp: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if !temp.exists() {
        return Ok(());
    }
    let owner = fs::read_to_string(temp.join(".kaplumba-owner")).map_err(|_| {
        format!(
            "refusing to remove unowned temporary directory {}",
            temp.display()
        )
    })?;
    if owner != TEMP_OWNER {
        return Err(format!(
            "refusing to remove unowned temporary directory {}",
            temp.display()
        )
        .into());
    }
    fs::remove_dir_all(temp)?;
    Ok(())
}

fn sync_tree(path: &Path) -> std::io::Result<()> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let child = entry.path();
        if child.is_dir() {
            sync_tree(&child)?;
        } else if child.is_file() {
            File::open(child)?.sync_all()?;
        }
    }
    File::open(path)?.sync_all()
}

fn repack(src: &Path, dst: &Path) -> Result<u64, Box<dyn std::error::Error>> {
    if !src.is_dir() {
        return Err(format!("source directory {} does not exist", src.display()).into());
    }
    if dst.exists() {
        return Err(format!("destination already exists: {}", dst.display()).into());
    }
    if src.canonicalize()? == dst.canonicalize().unwrap_or_else(|_| dst.to_path_buf()) {
        return Err("source and destination must differ".into());
    }
    let metadata = inspect_model_dir(src)?;
    if metadata
        .quantization
        .layout
        .as_deref()
        .is_some_and(|v| v == "colmajor")
    {
        return Err("source is already labeled colmajor".into());
    }
    let temp = owned_temp(dst)?;
    remove_stale_owned_temp(&temp)?;
    fs::create_dir(&temp)?;
    fs::write(temp.join(".kaplumba-owner"), TEMP_OWNER)?;
    let result = repack_into(src, &temp, &metadata);
    finalize_repack(&temp, dst, result)
}

fn finalize_repack(
    temp: &Path,
    dst: &Path,
    result: Result<u64, Box<dyn std::error::Error>>,
) -> Result<u64, Box<dyn std::error::Error>> {
    match result {
        Ok(bytes) => {
            fs::remove_file(temp.join(".kaplumba-owner"))?;
            sync_tree(&temp)?;
            let publish = verify_staged_manifest(&temp, None)
                .map_err(|error| format!("temporary output validation failed: {error}"))
                .and_then(|_| fs::rename(&temp, dst).map_err(|error| error.to_string()));
            match publish {
                Ok(()) => {
                    let parent = dst
                        .parent()
                        .filter(|parent| !parent.as_os_str().is_empty())
                        .unwrap_or_else(|| Path::new("."));
                    File::open(parent)?.sync_all()?;
                    Ok(bytes)
                }
                Err(error) => {
                    let _ = fs::remove_dir_all(&temp);
                    Err(error.into())
                }
            }
        }
        Err(error) => {
            let _ = fs::remove_dir_all(&temp);
            Err(error)
        }
    }
}

fn repack_into(
    src: &Path,
    dst: &Path,
    metadata: &kaplumba_engine::safetensors::CheckpointMetadata,
) -> Result<u64, Box<dyn std::error::Error>> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let path = entry.path();
        if path.extension().is_some_and(|v| v == "safetensors") {
            continue;
        }
        let target = dst.join(&name);
        if name == "quantization_config.json" {
            let mut value: Value = serde_json::from_slice(&fs::read(&path)?)?;
            mark_repacked_layout(&mut value)?;
            fs::write(target, serde_json::to_vec_pretty(&value)?)?;
        } else if path.is_file() {
            fs::copy(path, target)?;
        } else if path.is_dir() {
            copy_tree(&path, &target)?;
        }
    }
    let index: Value =
        serde_json::from_slice(&fs::read(src.join("model.safetensors.index.json"))?)?;
    let shards: BTreeSet<String> = index
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or("index has no weight_map")?
        .values()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    let mut total = 0;
    for shard in shards {
        total += repack_shard(&src.join(&shard), &dst.join(&shard), metadata)?;
    }
    let manifest = build_repack_manifest(src, dst, metadata)?;
    repack_manifest::write_manifest(dst, &manifest)?;
    verify_staged_manifest(dst, Some(&manifest))?;
    Ok(total)
}

fn add_total(
    totals: &mut BTreeMap<String, TensorTotals>,
    key: &str,
    bytes: u64,
) -> Result<(), String> {
    let total = totals.entry(key.to_owned()).or_default();
    total.tensors = total
        .tensors
        .checked_add(1)
        .ok_or_else(|| format!("manifest tensor count overflow for {key}"))?;
    total.bytes = total
        .bytes
        .checked_add(bytes)
        .ok_or_else(|| format!("manifest byte count overflow for {key}"))?;
    Ok(())
}

fn format_descriptor(bits: u8, codebook: &str, layout: &str) -> FormatDescriptor {
    FormatDescriptor {
        bits,
        codebook: codebook.to_owned(),
        layout: layout.to_owned(),
    }
}

fn build_repack_manifest(
    source: &Path,
    destination: &Path,
    metadata: &kaplumba_engine::safetensors::CheckpointMetadata,
) -> Result<RepackManifest, Box<dyn std::error::Error>> {
    let index: Value =
        serde_json::from_slice(&fs::read(source.join("model.safetensors.index.json"))?)?;
    let weight_map = index
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or("index has no weight_map")?;
    let mut shard_names = BTreeSet::new();
    for shard in weight_map.values() {
        shard_names.insert(
            shard
                .as_str()
                .ok_or("index shard name is not a string")?
                .to_owned(),
        );
    }
    let source_files = repack_manifest::inventory_files(source)?;
    let destination_files = repack_manifest::inventory_files(destination)?;
    let source_total_bytes = source_files.iter().try_fold(0u64, |sum, file| {
        sum.checked_add(file.size_bytes)
            .ok_or("source file byte total overflow")
    })?;
    let destination_total_bytes = destination_files.iter().try_fold(0u64, |sum, file| {
        sum.checked_add(file.size_bytes)
            .ok_or("destination file byte total overflow")
    })?;
    let mut source_headers = BTreeMap::new();
    let mut destination_headers = BTreeMap::new();
    for shard in &shard_names {
        source_headers.insert(shard.clone(), read_shard_header(&source.join(shard))?);
        destination_headers.insert(shard.clone(), read_shard_header(&destination.join(shard))?);
    }
    let mut tensors = Vec::new();
    let mut totals = BTreeMap::new();
    for (name, shard_value) in weight_map {
        let shard = shard_value
            .as_str()
            .ok_or("index shard name is not a string")?;
        let shard_path = Path::new(shard);
        let normalized_shard = repack_manifest::normalized_relative_path(shard_path)?;
        let source_header = source_headers
            .get(shard)
            .ok_or("source shard header missing")?;
        let destination_header = destination_headers
            .get(shard)
            .ok_or("destination shard header missing")?;
        let source_tensor = source_header
            .tensors
            .get(name)
            .ok_or_else(|| format!("source shard {shard} is missing tensor {name}"))?;
        let destination_tensor = destination_header
            .tensors
            .get(name)
            .ok_or_else(|| format!("destination shard {shard} is missing tensor {name}"))?;
        let transformed = is_layer_trellis(name);
        let class = if is_vision_tensor_name(name) {
            "vision"
        } else if name.contains("embed_tokens") || name.contains("token_embedding") {
            "embedding"
        } else if name.starts_with("lm_head.") || name.contains(".lm_head.") {
            "head"
        } else if transformed {
            "layer"
        } else {
            "copied"
        };
        let module = module_for_tensor(name);
        let storage = metadata.quantization.tensor_storage.get(module);
        let rate = storage.map(|value| {
            if module == "lm_head" {
                metadata.quantization.head_bits
            } else {
                value
                    .bits_per_weight
                    .filter(|bits| bits.fract() == 0.0)
                    .map(|bits| bits as u8)
                    .unwrap_or(metadata.quantization.bits as u8)
            }
        });
        let codebook = storage.map(|value| {
            value
                .codebook
                .clone()
                .unwrap_or_else(|| metadata.quantization.codebook.clone())
        });
        let source_layout = storage
            .and_then(|value| value.layout.as_deref())
            .or(metadata.quantization.layout.as_deref())
            .unwrap_or("rowmajor");
        let source_payload_offset = source_header
            .payload_start()
            .checked_add(source_tensor.start)
            .ok_or("manifest source payload offset overflow")?;
        let destination_payload_offset = destination_header
            .payload_start()
            .checked_add(destination_tensor.start)
            .ok_or("manifest destination payload offset overflow")?;
        let record = TensorRelationship {
            name: name.clone(),
            source_shard: normalized_shard.clone(),
            destination_shard: normalized_shard,
            source_start: source_tensor.start,
            destination_start: destination_tensor.start,
            byte_len: source_tensor.byte_len(),
            dtype: format!("{:?}", source_tensor.dtype),
            source_shape: source_tensor.shape.clone(),
            destination_shape: destination_tensor.shape.clone(),
            source_blake3: repack_manifest::hash_file_range(
                &source.join(shard_path),
                source_payload_offset,
                source_tensor.byte_len(),
            )?,
            destination_blake3: repack_manifest::hash_file_range(
                &destination.join(shard_path),
                destination_payload_offset,
                destination_tensor.byte_len(),
            )?,
            transformation: if transformed {
                "tile-grid-transpose"
            } else {
                "copy"
            }
            .to_owned(),
            rate,
            codebook,
            layout: storage.map(|_| {
                if transformed {
                    "colmajor".to_owned()
                } else {
                    source_layout.to_owned()
                }
            }),
            class: class.to_owned(),
        };
        add_total(&mut totals, class, record.byte_len)?;
        add_total(
            &mut totals,
            if transformed { "transformed" } else { "copied" },
            record.byte_len,
        )?;
        tensors.push(record);
    }
    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    let mut manifest = RepackManifest {
        schema_major: MANIFEST_MAJOR,
        schema_minor: MANIFEST_MINOR,
        repacker_name: "kaplumba-exl3-repack".into(),
        repacker_version: env!("CARGO_PKG_VERSION").into(),
        source_format: format_descriptor(
            metadata.quantization.bits as u8,
            &metadata.quantization.codebook,
            "rowmajor",
        ),
        destination_format: format_descriptor(
            metadata.quantization.bits as u8,
            &metadata.quantization.codebook,
            "colmajor",
        ),
        source_files,
        destination_files,
        source_shard_count: u64::try_from(shard_names.len())?,
        destination_shard_count: u64::try_from(shard_names.len())?,
        tensor_count: u64::try_from(weight_map.len())?,
        source_total_bytes,
        destination_total_bytes,
        tensors,
        totals,
    };
    // File identities are sorted and paths are relative; all inputs are stable
    // regardless of directory enumeration order.
    manifest.source_files.sort_by(|a, b| a.path.cmp(&b.path));
    manifest
        .destination_files
        .sort_by(|a, b| a.path.cmp(&b.path));
    Ok(manifest)
}

fn verify_staged_manifest(
    directory: &Path,
    expected: Option<&RepackManifest>,
) -> Result<(), Box<dyn std::error::Error>> {
    let observed = repack_manifest::load_and_verify(directory)?;
    if expected.is_some_and(|expected| &observed != expected) {
        return Err("staged repack manifest differs from generated identity".into());
    }
    let metadata = inspect_model_dir(directory)?;
    let expected_format = FormatDescriptor {
        bits: metadata.quantization.bits as u8,
        codebook: metadata.quantization.codebook,
        layout: metadata.quantization.layout.unwrap_or_default(),
    };
    if observed.destination_format != expected_format {
        return Err(format!(
            "staged manifest descriptor mismatch: expected {:?}, observed {:?}",
            expected_format, observed.destination_format
        )
        .into());
    }
    Ok(())
}

fn copy_tree(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir(dst)?;
    for e in fs::read_dir(src)? {
        let e = e?;
        let p = e.path();
        let q = dst.join(e.file_name());
        if p.is_dir() {
            copy_tree(&p, &q)?;
        } else if p.is_file() {
            fs::copy(p, q)?;
        }
    }
    Ok(())
}

fn repack_shard(
    src: &Path,
    dst: &Path,
    metadata: &kaplumba_engine::safetensors::CheckpointMetadata,
) -> Result<u64, Box<dyn std::error::Error>> {
    let header = read_shard_header(src)?;
    let mut transformed = BTreeMap::new();
    let mut input = BufReader::new(File::open(src)?);
    input.seek(SeekFrom::Start(8))?;
    let mut header_bytes = vec![0; usize::try_from(header.header_len)?];
    input.read_exact(&mut header_bytes)?;
    let mut json: Value = serde_json::from_slice(&header_bytes)?;
    let obj = json.as_object_mut().ok_or("shard header must be object")?;
    let mut entries: Vec<_> = header.tensors.values().cloned().collect();
    entries.sort_by_key(|t| t.start);
    let mut cursor = 0u64;
    let mut plans = Vec::with_capacity(entries.len());
    for tensor in entries {
        let start = cursor.checked_add(63).ok_or("offset overflow")? & !63;
        let end = start
            .checked_add(tensor.byte_len())
            .ok_or("offset overflow")?;
        let item = obj
            .get_mut(&tensor.name)
            .and_then(Value::as_object_mut)
            .ok_or("missing tensor header object")?;
        if is_layer_trellis(&tensor.name) {
            let module = module_for_tensor(&tensor.name);
            let desc = metadata
                .quantization
                .tensor_storage
                .get(module)
                .ok_or_else(|| format!("missing module descriptor for {module}"))?
                .descriptor(
                    module,
                    Exl3Codebook::parse(&metadata.quantization.codebook)?,
                    metadata.quantization.layout.as_deref(),
                )?;
            if desc.layout != Exl3Layout::RowMajor {
                return Err(format!("{module} is not row-major").into());
            }
            let bits = desc.rate;
            if tensor.shape.len() != 3 || tensor.shape[2] != usize::from(bits) * 16 {
                return Err(format!("invalid trellis geometry for {module}").into());
            }
            item.insert(
                "shape".into(),
                json!([tensor.shape[1], tensor.shape[0], tensor.shape[2]]),
            );
        }
        item.insert("data_offsets".into(), json!([start, end]));
        plans.push((tensor, start, end));
        cursor = end;
    }
    let mut out_header = serde_json::to_vec(&json)?;
    let initial_header_len = u64::try_from(out_header.len())?;
    let pad = usize::try_from((64 - (8 + initial_header_len) % 64) % 64)?;
    out_header.extend(std::iter::repeat_n(b' ', pad));
    let mut output = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(dst)?;
    let padded_header_len = u64::try_from(out_header.len())?;
    output.write_all(&padded_header_len.to_le_bytes())?;
    output.write_all(&out_header)?;
    let payload = header.payload_start();
    for (tensor, start, _end) in plans {
        let output_start = 8u64
            .checked_add(padded_header_len)
            .ok_or("output payload offset overflow")?
            .checked_add(start)
            .ok_or("output offset overflow")?;
        if is_layer_trellis(&tensor.name) {
            let module = module_for_tensor(&tensor.name);
            let desc = metadata
                .quantization
                .tensor_storage
                .get(module)
                .ok_or("missing module descriptor")?
                .descriptor(
                    module,
                    Exl3Codebook::parse(&metadata.quantization.codebook)?,
                    metadata.quantization.layout.as_deref(),
                )?;
            if !tensor.byte_len().is_multiple_of(2) {
                return Err("trellis payload has odd byte count".into());
            }
            let rate = BitRate::Integer(desc.rate);
            let cb = codebook(desc.codebook);
            let words_per_tile = usize::from(desc.rate) * 16;
            let tile_bytes = words_per_tile.checked_mul(2).ok_or("tile size overflow")?;
            if tensor.shape.len() != 3 || tensor.shape[0] == 0 || tensor.shape[1] == 0 {
                return Err(format!("malformed trellis dimensions for {}", tensor.name).into());
            }
            let total_tiles = tensor.shape[0]
                .checked_mul(tensor.shape[1])
                .ok_or("trellis tile count overflow")?;
            let expected_len = u64::try_from(total_tiles)?
                .checked_mul(u64::try_from(tile_bytes)?)
                .ok_or("trellis byte count overflow")?;
            if tensor.byte_len() != expected_len {
                return Err(format!("malformed trellis byte geometry for {}", tensor.name).into());
            }
            transformed.insert(
                tensor.name.clone(),
                TileGrid {
                    tiles_k: tensor.shape[0],
                    tiles_n: tensor.shape[1],
                    tile_bytes,
                },
            );
            let sample_indices = [0, total_tiles / 2, total_tiles - 1];
            let mut sample_values = Vec::with_capacity(sample_indices.len());
            let mut tile = vec![0u8; tile_bytes];
            output.set_len(
                output_start
                    .checked_add(tensor.byte_len())
                    .ok_or("output size overflow")?,
            )?;
            for tk in 0..tensor.shape[0] {
                for tn in 0..tensor.shape[1] {
                    let source_tile = tk
                        .checked_mul(tensor.shape[1])
                        .and_then(|base| base.checked_add(tn))
                        .ok_or("source tile index overflow")?;
                    let source_tile_byte_offset = source_tile
                        .checked_mul(tile_bytes)
                        .ok_or("source tile byte offset overflow")?;
                    let source_offset = payload
                        .checked_add(tensor.start)
                        .and_then(|value| {
                            u64::try_from(source_tile_byte_offset)
                                .ok()
                                .and_then(|offset| value.checked_add(offset))
                        })
                        .ok_or("source tile offset overflow")?;
                    input.seek(SeekFrom::Start(source_offset))?;
                    input.read_exact(&mut tile)?;
                    if sample_indices.contains(&source_tile) {
                        let words: Vec<u16> = tile
                            .chunks_exact(2)
                            .map(|b| u16::from_le_bytes([b[0], b[1]]))
                            .collect();
                        sample_values
                            .push((tn * tensor.shape[0] + tk, decode_tile(&words, rate, cb)?));
                    }
                    let target_tile = tn
                        .checked_mul(tensor.shape[0])
                        .and_then(|base| base.checked_add(tk))
                        .ok_or("target tile index overflow")?;
                    let target_tile_byte_offset = target_tile
                        .checked_mul(tile_bytes)
                        .ok_or("target tile byte offset overflow")?;
                    let target_offset = output_start
                        .checked_add(u64::try_from(target_tile_byte_offset)?)
                        .ok_or("target tile offset overflow")?;
                    output.seek(SeekFrom::Start(target_offset))?;
                    output.write_all(&tile)?;
                }
            }
            for (target_tile, expected) in sample_values {
                let target_byte_offset = target_tile
                    .checked_mul(tile_bytes)
                    .ok_or("sample target byte offset overflow")?;
                output.seek(SeekFrom::Start(
                    output_start
                        .checked_add(u64::try_from(target_byte_offset)?)
                        .ok_or("sample target offset overflow")?,
                ))?;
                let mut bytes = vec![0; tile_bytes];
                output.read_exact(&mut bytes)?;
                let words: Vec<u16> = bytes
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect();
                if decode_tile(&words, rate, cb)? != expected {
                    return Err(format!(
                        "sample decode changed for {} output tile {target_tile}",
                        tensor.name
                    )
                    .into());
                }
            }
        } else {
            let len = usize::try_from(tensor.byte_len())?;
            input.seek(SeekFrom::Start(
                payload
                    .checked_add(tensor.start)
                    .ok_or("source tensor offset overflow")?,
            ))?;
            output.seek(SeekFrom::Start(output_start))?;
            let mut remaining = len;
            let mut buffer = vec![0u8; 8 * 1024 * 1024];
            while remaining > 0 {
                let chunk = remaining.min(buffer.len());
                input.read_exact(&mut buffer[..chunk])?;
                output.write_all(&buffer[..chunk])?;
                remaining -= chunk;
            }
        }
    }
    output.set_len(
        8u64.checked_add(padded_header_len)
            .ok_or("output payload offset overflow")?
            .checked_add(cursor)
            .ok_or("output size overflow")?,
    )?;
    output.sync_all()?;
    drop(output);
    verify_repacked_shard(src, dst, &transformed)?;
    Ok(fs::metadata(dst)?.len())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let src = expand_tilde(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("~/.kaplumba/models/Gxma/Gxma"),
    );
    let dst = expand_tilde(
        args.get(2)
            .map(String::as_str)
            .unwrap_or("~/.kaplumba/models/Gxma-repacked"),
    );
    println!("Repacking {} -> {}", src.display(), dst.display());
    let start = Instant::now();
    let bytes = repack(&src, &dst)?;
    println!(
        "Published {} bytes in {:.1}s",
        bytes,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, SeekFrom, Write};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_dir() -> PathBuf {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("kaplumba-repack-{}-{id}", std::process::id()))
    }

    fn write_fixture_shard(path: &Path, tensors: Vec<(String, Vec<usize>, Vec<u8>)>) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, bytes) in tensors {
            let start = payload.len();
            let end = start + bytes.len();
            header.insert(
                name,
                json!({"dtype":"U16", "shape":shape, "data_offsets":[start,end]}),
            );
            payload.extend(bytes);
        }
        let mut header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let pad = (64 - (8 + header.len()) % 64) % 64;
        header.extend(std::iter::repeat_n(b' ', pad));
        let mut file = File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&payload).unwrap();
    }

    fn make_repack_pair(base: &Path) -> (PathBuf, PathBuf, BTreeMap<String, TileGrid>) {
        let source_path = base.join("source.safetensors");
        let destination_path = base.join("destination.safetensors");
        let mut source_tensors = Vec::new();
        let mut destination_tensors = Vec::new();
        let mut transformed = BTreeMap::new();
        for rate in 1..=8usize {
            let name = format!("model.layers.0.rate_{rate}.trellis");
            let tile_bytes = rate * 32;
            let mut source = Vec::new();
            let mut destination = vec![0; tile_bytes * 6];
            for tk in 0..2 {
                for tn in 0..3 {
                    let source_index = tk * 3 + tn;
                    let destination_index = tn * 2 + tk;
                    let tile: Vec<u8> = (0..tile_bytes)
                        .map(|byte| {
                            (rate as u8)
                                .wrapping_mul(19)
                                .wrapping_add((source_index * 37 + byte) as u8)
                        })
                        .collect();
                    source.extend_from_slice(&tile);
                    destination
                        [destination_index * tile_bytes..(destination_index + 1) * tile_bytes]
                        .copy_from_slice(&tile);
                }
            }
            source_tensors.push((name.clone(), vec![2, 3, rate * 16], source));
            destination_tensors.push((name.clone(), vec![3, 2, rate * 16], destination));
            transformed.insert(
                name,
                TileGrid {
                    tiles_k: 2,
                    tiles_n: 3,
                    tile_bytes,
                },
            );
        }
        let copied: Vec<u8> = (0..8194).map(|index| (index * 13) as u8).collect();
        source_tensors.push((
            "model.vision_tower.proj.weight".into(),
            vec![4097],
            copied.clone(),
        ));
        destination_tensors.push(("model.vision_tower.proj.weight".into(), vec![4097], copied));
        write_fixture_shard(&source_path, source_tensors);
        write_fixture_shard(&destination_path, destination_tensors);
        (source_path, destination_path, transformed)
    }

    #[test]
    fn refuses_existing_destination_before_reading_checkpoint() {
        let base = temp_dir();
        let src = base.join("src");
        let dst = base.join("dst");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&dst).unwrap();
        fs::write(dst.join("sentinel"), b"keep").unwrap();
        assert!(
            repack(&src, &dst)
                .unwrap_err()
                .to_string()
                .contains("already exists")
        );
        assert_eq!(fs::read(dst.join("sentinel")).unwrap(), b"keep");
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn only_layer_trellises_are_transposed() {
        assert!(is_layer_trellis("model.layers.0.self_attn.q_proj.trellis"));
        assert!(!is_layer_trellis("lm_head.trellis"));
        assert!(!is_layer_trellis("model.language_model.lm_head.trellis"));
        assert!(!is_layer_trellis("model.vision_tower.proj.trellis"));
    }

    #[test]
    fn repacked_layout_marks_copied_head_rowmajor_and_preserves_explicit_override() {
        let mut value = json!({
            "tensor_storage": {
                "lm_head": {
                    "quant_format": "exl3",
                    "bits_per_weight": 8,
                    "stored_tensors": {
                        "lm_head.suh": {"shape": [1], "n_bytes": 2, "dtype": "torch.float16"},
                        "lm_head.svh": {"shape": [1], "n_bytes": 2, "dtype": "torch.float16"}
                    }
                },
                "layer": {"quant_format": "exl3", "bits_per_weight": 4}
            }
        });
        mark_repacked_layout(&mut value).unwrap();
        assert_eq!(value["layout"], "colmajor");
        assert_eq!(value["tensor_storage"]["lm_head"]["layout"], "rowmajor");
        assert!(value["tensor_storage"]["layer"].get("layout").is_none());
        let head_storage: kaplumba_engine::config::TensorStorage =
            serde_json::from_value(value["tensor_storage"]["lm_head"].clone()).unwrap();
        let head_descriptor = head_storage
            .descriptor("lm_head", Exl3Codebook::Mcg, Some("colmajor"))
            .unwrap();
        assert_eq!(head_descriptor.layout, Exl3Layout::RowMajor);

        value["tensor_storage"]["lm_head"]["layout"] = json!("colmajor");
        mark_repacked_layout(&mut value).unwrap();
        assert_eq!(value["tensor_storage"]["lm_head"]["layout"], "colmajor");
    }

    #[test]
    fn repacked_layout_handles_configs_without_a_head_storage_entry() {
        let mut value = json!({"tensor_storage": {}});
        mark_repacked_layout(&mut value).unwrap();
        assert_eq!(value["layout"], "colmajor");
        assert!(value["tensor_storage"].get("lm_head").is_none());
    }

    #[test]
    fn temp_path_is_a_sibling_with_owned_name() {
        let dst = Path::new("/tmp/checkpoint-repacked");
        assert_eq!(
            owned_temp(dst).unwrap(),
            Path::new("/tmp/.checkpoint-repacked.kaplumba-repack.tmp")
        );
    }

    #[test]
    fn refuses_to_remove_an_unowned_stale_temporary() {
        let temp = temp_dir();
        fs::create_dir_all(&temp).unwrap();
        fs::write(temp.join("sentinel"), b"keep").unwrap();
        assert!(
            remove_stale_owned_temp(&temp)
                .unwrap_err()
                .to_string()
                .contains("unowned")
        );
        assert_eq!(fs::read(temp.join("sentinel")).unwrap(), b"keep");
        fs::remove_dir_all(temp).unwrap();
    }

    #[test]
    fn removes_only_a_marked_stale_temporary() {
        let temp = temp_dir();
        fs::create_dir_all(&temp).unwrap();
        fs::write(temp.join(".kaplumba-owner"), TEMP_OWNER).unwrap();
        remove_stale_owned_temp(&temp).unwrap();
        assert!(!temp.exists());
    }

    #[test]
    fn verifies_every_tile_for_all_integer_rates_and_rectangular_grids() {
        let base = temp_dir();
        fs::create_dir_all(&base).unwrap();
        let (source, destination, transformed) = make_repack_pair(&base);
        verify_repacked_shard(&source, &destination, &transformed).unwrap();
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn verifies_each_shard_in_a_multishard_checkpoint() {
        let base = temp_dir();
        fs::create_dir_all(&base).unwrap();
        for shard in 1..=2 {
            let shard_dir = base.join(format!("shard-{shard}"));
            fs::create_dir_all(&shard_dir).unwrap();
            let (source, destination, transformed) = make_repack_pair(&shard_dir);
            verify_repacked_shard(&source, &destination, &transformed).unwrap();
        }
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn reports_first_transformed_tile_mismatch() {
        let base = temp_dir();
        fs::create_dir_all(&base).unwrap();
        let (source, destination, transformed) = make_repack_pair(&base);
        let name = "model.layers.0.rate_4.trellis";
        let info = read_shard_header(&destination).unwrap().tensors[name].clone();
        let payload = read_shard_header(&destination).unwrap().payload_start();
        let target_tile = 1 * 2 + 0;
        let byte_offset =
            payload + info.start + (target_tile * transformed[name].tile_bytes) as u64;
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&destination)
            .unwrap();
        file.seek(SeekFrom::Start(byte_offset)).unwrap();
        file.write_all(&[0xff]).unwrap();
        let error = verify_repacked_shard(&source, &destination, &transformed)
            .unwrap_err()
            .to_string();
        assert!(error.contains(name), "{error}");
        assert!(error.contains("tk=0, tn=1"), "{error}");
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn compares_every_copied_byte_and_reports_relative_offset() {
        let base = temp_dir();
        fs::create_dir_all(&base).unwrap();
        let (source, destination, transformed) = make_repack_pair(&base);
        let name = "model.vision_tower.proj.weight";
        let info = read_shard_header(&destination).unwrap().tensors[name].clone();
        let payload = read_shard_header(&destination).unwrap().payload_start();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&destination)
            .unwrap();
        file.seek(SeekFrom::Start(payload + info.start + 4097))
            .unwrap();
        file.write_all(&[0xff]).unwrap();
        let error = verify_repacked_shard(&source, &destination, &transformed)
            .unwrap_err()
            .to_string();
        assert!(error.contains(name), "{error}");
        assert!(error.contains("relative byte 4097"), "{error}");
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn rejects_truncated_source_or_destination_payload() {
        for truncate_source in [true, false] {
            let base = temp_dir();
            fs::create_dir_all(&base).unwrap();
            let (source, destination, transformed) = make_repack_pair(&base);
            let truncated = if truncate_source {
                &source
            } else {
                &destination
            };
            OpenOptions::new()
                .write(true)
                .open(truncated)
                .unwrap()
                .set_len(64)
                .unwrap();
            assert!(verify_repacked_shard(&source, &destination, &transformed).is_err());
            fs::remove_dir_all(base).unwrap();
        }
    }

    #[test]
    fn rejects_malformed_transform_geometry_before_comparing_payload() {
        let base = temp_dir();
        fs::create_dir_all(&base).unwrap();
        let (source, destination, mut transformed) = make_repack_pair(&base);
        transformed
            .get_mut("model.layers.0.rate_4.trellis")
            .unwrap()
            .tiles_k = 3;
        let error = verify_repacked_shard(&source, &destination, &transformed)
            .unwrap_err()
            .to_string();
        assert!(error.contains("geometry mismatch"), "{error}");
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn injected_partial_write_failure_removes_temp_without_publishing() {
        let base = temp_dir();
        let temp = base.join(".dst.kaplumba-repack.tmp");
        let dst = base.join("dst");
        fs::create_dir_all(&temp).unwrap();
        fs::write(temp.join(".kaplumba-owner"), TEMP_OWNER).unwrap();
        fs::write(
            temp.join("model-00001-of-00001.safetensors"),
            b"partial shard",
        )
        .unwrap();

        let result = finalize_repack(&temp, &dst, Err("injected shard write failure".into()));

        assert!(result.unwrap_err().to_string().contains("injected shard"));
        assert!(!temp.exists());
        assert!(!dst.exists());
        fs::remove_dir_all(base).unwrap();
    }
}
