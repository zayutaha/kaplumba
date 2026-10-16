//! Freeze a prompt whose *rendered* user turn has an exact target-token count.
//!
//! This is a CPU-only fixture tool: it loads the tokenizer, never model weights.
//! Usage:
//!   cargo run --release -p kaplumba-engine --example mtp_fixture_tokens -- \
//!     MODEL_DIR SOURCE_FILE OUTPUT_PROMPT TARGET_TOKENS QUESTION

use std::{env, fs, path::Path};

use kaplumba_engine::tokenizer::GemmaTokenizer;
use serde_json::Value;

fn main() {
    if let Err(error) = run() {
        eprintln!("mtp_fixture_tokens: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--count") {
        if args.len() != 3 {
            return Err("usage: mtp_fixture_tokens --count MODEL_DIR PROMPT_FILE".into());
        }
        let prompt = fs::read_to_string(&args[2])?;
        let tokenizer = GemmaTokenizer::from_model_dir(Path::new(&args[1]))?;
        println!("{}", tokenizer.encode_prompt(&prompt)?.len());
        return Ok(());
    }
    if args.first().is_some_and(|arg| arg == "--verify") {
        if args.len() != 3 {
            return Err("usage: mtp_fixture_tokens --verify MODEL_DIR MANIFEST_JSON".into());
        }
        return verify_manifest(Path::new(&args[1]), Path::new(&args[2]));
    }
    if args.len() != 5 {
        return Err(
            "usage: mtp_fixture_tokens MODEL_DIR SOURCE_FILE OUTPUT_PROMPT TARGET_TOKENS QUESTION"
                .into(),
        );
    }
    let target = parse_target(&args[3])?;
    let source = fs::read_to_string(&args[1])?
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n");
    if source.trim().is_empty() {
        return Err("SOURCE_FILE is empty".into());
    }
    let tokenizer = GemmaTokenizer::from_model_dir(Path::new(&args[0]))?;
    let prefix = "Use the following material as context. Answer the request at the end.";
    let content = exact_prompt(&tokenizer, prefix, &source, &args[4], target)?;
    let count = tokenizer.encode_prompt(&content)?.len();
    if count != target {
        return Err(format!("internal count mismatch: expected {target}, got {count}").into());
    }
    let output = Path::new(&args[2]);
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(output, content)?;
    println!(
        "{} tokens={} bytes={}",
        output.display(),
        count,
        fs::metadata(output)?.len()
    );
    Ok(())
}

fn verify_manifest(
    model_dir: &Path,
    manifest_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let manifest: Value = serde_json::from_slice(&fs::read(manifest_path)?)?;
    let tokenizer_path = model_dir.join("tokenizer.json");
    let expected_tokenizer = manifest["tokenizer"]["tokenizer_json_sha256"]
        .as_str()
        .ok_or("manifest missing tokenizer hash")?;
    let actual_tokenizer = sha256(&tokenizer_path)?;
    if actual_tokenizer != expected_tokenizer {
        return Err(format!(
            "tokenizer hash mismatch: expected {expected_tokenizer}, got {actual_tokenizer}"
        )
        .into());
    }
    let tokenizer = GemmaTokenizer::from_model_dir(model_dir)?;
    let fixtures = manifest["fixtures"]
        .as_array()
        .ok_or("manifest fixtures must be an array")?;
    for fixture in fixtures {
        let path = fixture["prompt_file"]
            .as_str()
            .ok_or("fixture missing prompt_file")?;
        let expected_hash = fixture["prompt_sha256"]
            .as_str()
            .ok_or("fixture missing prompt_sha256")?;
        let expected_tokens = fixture["context_tokens"]
            .as_u64()
            .ok_or("fixture missing context_tokens")? as usize;
        let expected_bytes = fixture["prompt_bytes"]
            .as_u64()
            .ok_or("fixture missing prompt_bytes")?;
        let actual_hash = sha256(Path::new(path))?;
        if actual_hash != expected_hash {
            return Err(format!(
                "prompt hash mismatch for {path}: expected {expected_hash}, got {actual_hash}"
            )
            .into());
        }
        let actual_bytes = fs::metadata(path)?.len();
        if actual_bytes != expected_bytes {
            return Err(format!(
                "byte length mismatch for {path}: expected {expected_bytes}, got {actual_bytes}"
            )
            .into());
        }
        let prompt = fs::read_to_string(path)?;
        let actual_tokens = tokenizer.encode_prompt(&prompt)?.len();
        if actual_tokens != expected_tokens {
            return Err(format!(
                "token count mismatch for {path}: expected {expected_tokens}, got {actual_tokens}"
            )
            .into());
        }
    }
    println!("verified {} exact prompt fixtures", fixtures.len());
    Ok(())
}

fn sha256(path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let output = std::process::Command::new("shasum")
        .args(["-a", "256"])
        .arg(path)
        .output()?;
    if !output.status.success() {
        return Err(format!("shasum failed for {}", path.display()).into());
    }
    let text = String::from_utf8(output.stdout)?;
    Ok(text
        .split_whitespace()
        .next()
        .ok_or("empty shasum output")?
        .to_owned())
}

fn parse_target(value: &str) -> Result<usize, Box<dyn std::error::Error>> {
    let target: usize = value.parse()?;
    if target == 0 {
        return Err("TARGET_TOKENS must be positive".into());
    }
    Ok(target)
}

fn nearest_boundary(boundaries: &[usize], byte_guess: usize) -> usize {
    boundaries
        .partition_point(|&byte| byte < byte_guess)
        .min(boundaries.len() - 1)
}

fn exact_prompt(
    tokenizer: &GemmaTokenizer,
    prefix: &str,
    source: &str,
    question: &str,
    target: usize,
) -> Result<String, Box<dyn std::error::Error>> {
    let boundaries: Vec<usize> = source
        .char_indices()
        .map(|(index, _)| index)
        .chain(std::iter::once(source.len()))
        .collect();
    let render = |end: usize| {
        format!(
            "{prefix}\n\n{}\n\nRequest: {question}",
            source[..end].trim_end()
        )
    };
    let count_at = |end: usize| -> Result<usize, Box<dyn std::error::Error>> {
        Ok(tokenizer.encode_prompt(&render(end))?.len())
    };

    let full_prompt = render(source.len());
    let (full_ids, offsets) = tokenizer.encode_prompt_with_offsets(&full_prompt)?;
    if full_ids.len() < target {
        return Err(format!("source is too short to reach {target} tokens").into());
    }
    let rendered_body_start = "<bos><|turn>user\n".len() + prefix.len() + 2;
    let source_end = rendered_body_start + source.len();
    let suffix_tokens = offsets.iter().filter(|(_, end)| *end > source_end).count();
    let body_target = target.saturating_sub(suffix_tokens).max(1);
    let byte_guess = offsets[body_target - 1]
        .1
        .saturating_sub(rendered_body_start)
        .min(source.len());
    let center = nearest_boundary(&boundaries, byte_guess);
    let center_count = count_at(boundaries[center])?;

    // Offsets from the full prompt put us near the target boundary. Re-encode
    // a narrow neighborhood because truncation changes BPE merges at the cut.
    for radius in 0..=32 {
        for index in [
            center.saturating_sub(radius),
            (center + radius).min(boundaries.len() - 1),
        ] {
            let prompt = render(boundaries[index]);
            if count_at(boundaries[index])? == target {
                return Ok(prompt);
            }
        }
    }
    Err(format!("could not form exactly {target} tokens near source byte {byte_guess}; center count {center_count}; suffix tokens {suffix_tokens}").into())
}

#[cfg(test)]
mod tests {
    #[test]
    fn byte_guess_selects_utf8_boundary_at_or_after_guess() {
        let boundaries = [0, 1, 4, 6];
        assert_eq!(super::nearest_boundary(&boundaries, 2), 2);
        assert_eq!(super::nearest_boundary(&boundaries, 6), 3);
        assert_eq!(super::nearest_boundary(&boundaries, 99), 3);
    }

    #[test]
    fn target_parser_accepts_positive_counts_and_rejects_invalid_values() {
        assert_eq!(super::parse_target("8192").unwrap(), 8192);
        assert!(super::parse_target("0").is_err());
        assert!(super::parse_target("many").is_err());
    }
}
