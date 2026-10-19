//! Transactional offline EXL3 row-major to column-major repacker.
use kaplumba_engine::config::{Exl3Codebook, Exl3Layout};
use kaplumba_engine::exl3::{BitRate, Codebook, decode_tile, reorder_tensor_to_colmajor_rate};
use kaplumba_engine::safetensors::{inspect_model_dir, read_shard_header};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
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
    name.ends_with(".trellis") && !name.ends_with("lm_head.trellis")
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
    match result {
        Ok(bytes) => {
            fs::remove_file(temp.join(".kaplumba-owner"))?;
            let publish = inspect_model_dir(&temp)
                .map_err(|error| format!("temporary output validation failed: {error}"))
                .and_then(|_| fs::rename(&temp, dst).map_err(|error| error.to_string()));
            match publish {
                Ok(()) => Ok(bytes),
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
    let mut output = BufWriter::new(File::create(dst)?);
    output.write_all(&(out_header.len() as u64).to_le_bytes())?;
    output.write_all(&out_header)?;
    let payload = header.payload_start();
    let mut written = 0u64;
    for (tensor, start, end) in plans {
        if start > written {
            output.write_all(&vec![0; usize::try_from(start - written)?])?;
        }
        let len = usize::try_from(tensor.byte_len())?;
        input.seek(SeekFrom::Start(payload + tensor.start))?;
        let mut raw = vec![0; len];
        input.read_exact(&mut raw)?;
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
            let mut words: Vec<u16> = raw
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            if words.len() * 2 != raw.len() {
                return Err("trellis payload has odd byte count".into());
            }
            drop(raw);
            let reordered = reorder_tensor_to_colmajor_rate(
                &words,
                tensor.shape[0] * 16,
                tensor.shape[1] * 16,
                desc.rate,
            )?;
            let rate = BitRate::Integer(desc.rate);
            let cb = codebook(desc.codebook);
            let width = usize::from(desc.rate) * 16;
            let total_tiles = tensor.shape[0] * tensor.shape[1];
            for tile in [0, total_tiles / 2, total_tiles.saturating_sub(1)] {
                let tk = tile / tensor.shape[1];
                let tn = tile % tensor.shape[1];
                let before = decode_tile(&words[tile * width..(tile + 1) * width], rate, cb)?;
                let after_index = (tn * tensor.shape[0] + tk) * width;
                let after = decode_tile(&reordered[after_index..after_index + width], rate, cb)?;
                if before != after {
                    return Err(
                        format!("sample decode changed for {} tile {tile}", tensor.name).into(),
                    );
                }
            }
            words.clear();
            for word in reordered {
                output.write_all(&word.to_le_bytes())?;
            }
        } else {
            output.write_all(&raw)?;
        }
        written = end;
    }
    output.flush()?;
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
}
