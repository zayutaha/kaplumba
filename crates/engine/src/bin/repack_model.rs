//! Transactional offline EXL3 row-major to column-major repacker.
use kaplumba_engine::config::{Exl3Codebook, Exl3Layout};
use kaplumba_engine::exl3::{BitRate, Codebook, decode_tile};
use kaplumba_engine::safetensors::{inspect_model_dir, is_vision_tensor_name, read_shard_header};
use serde_json::{Value, json};
use std::collections::BTreeSet;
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

fn is_layer_trellis(name: &str) -> bool {
    name.ends_with(".trellis") && !name.ends_with("lm_head.trellis") && !is_vision_tensor_name(name)
}

const TEMP_OWNER: &str = "kaplumba-exl3-repack-v1";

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
            let publish = inspect_model_dir(&temp)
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
            value
                .as_object_mut()
                .ok_or("quantization config must be an object")?
                .insert("layout".into(), json!("colmajor"));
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
    Ok(total)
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
    let pad = (64 - (8 + out_header.len()) % 64) % 64;
    out_header.extend(std::iter::repeat_n(b' ', pad));
    let mut output = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(dst)?;
    output.write_all(&(out_header.len() as u64).to_le_bytes())?;
    output.write_all(&out_header)?;
    let payload = header.payload_start();
    for (tensor, start, _end) in plans {
        let output_start = (8 + out_header.len() as u64)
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
                    let source_tile = tk * tensor.shape[1] + tn;
                    let source_offset = payload
                        .checked_add(tensor.start)
                        .and_then(|value| value.checked_add((source_tile * tile_bytes) as u64))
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
                    let target_tile = tn * tensor.shape[0] + tk;
                    let target_offset = output_start
                        .checked_add((target_tile * tile_bytes) as u64)
                        .ok_or("target tile offset overflow")?;
                    output.seek(SeekFrom::Start(target_offset))?;
                    output.write_all(&tile)?;
                }
            }
            for (target_tile, expected) in sample_values {
                output.seek(SeekFrom::Start(
                    output_start + (target_tile * tile_bytes) as u64,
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
            input.seek(SeekFrom::Start(payload + tensor.start))?;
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
        (8 + out_header.len() as u64)
            .checked_add(cursor)
            .ok_or("output size overflow")?,
    )?;
    output.sync_all()?;
    drop(output);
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
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir() -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("kaplumba-repack-{}-{stamp}", std::process::id()))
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
