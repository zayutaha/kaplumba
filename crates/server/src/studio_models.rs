//! Discovery and stable identifiers for local Studio model choices.
//!
//! This module never loads weights. It only inspects immediate model roots
//! and leaves Splash's own preparation/model checks to the manager process.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelSource {
    Gguf(PathBuf),
    ModelDirectory(PathBuf),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelCandidate {
    /// Opaque ID for API requests; never a filesystem path.
    pub id: String,
    pub name: String,
    pub root: PathBuf,
    pub source: ModelSource,
    pub mmproj: Option<PathBuf>,
}

/// Return true for the pinned Qwen4 Q4_K_XL target supported by the local
/// llama.cpp route. This deliberately does not match other Qwen4 quantizations.
pub fn is_qwen4_q4_xl(candidate: &ModelCandidate) -> bool {
    let ModelSource::Gguf(path) = &candidate.source else {
        return false;
    };
    let filename = path.file_name().unwrap_or_default().to_string_lossy();
    filename.starts_with("Qwen4-35B-A3B-UD-Q4_K_XL-") && filename.ends_with("-of-00002.gguf")
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveryIssue {
    pub name: String,
    pub reason: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Discovery {
    pub candidates: Vec<ModelCandidate>,
    pub issues: Vec<DiscoveryIssue>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ModelChoice {
    pub id: String,
    pub name: String,
    pub family: Option<String>,
    pub enabled: bool,
    pub reason: Option<String>,
    pub current: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedChoice {
    pub choice: ModelChoice,
    pub model_dir: PathBuf,
}

/// Ask the installed Splash package to prepare and validate a candidate.
/// The invoked code is the release's official local-preparation API; no
/// model process is loaded and no Hub request is made.
pub fn prepare_candidate(
    python: &Path,
    release: &Path,
    splash_models_dir: &Path,
    candidate: &ModelCandidate,
    draft_dirs: &[PathBuf],
) -> Result<PreparedChoice, String> {
    let target = match &candidate.source {
        ModelSource::Gguf(path) | ModelSource::ModelDirectory(path) => path,
    };
    let choices: Vec<Option<&PathBuf>> = if draft_dirs.is_empty() {
        vec![None]
    } else {
        draft_dirs.iter().map(Some).collect()
    };
    let mut errors = Vec::new();
    for draft in choices {
        let script = r#"
import sys
from install.local import prepare_local_model
target, models_dir, draft, mmproj = sys.argv[1:]
kwargs = {"models_dir": models_dir}
if draft:
    kwargs["draft"] = draft
if mmproj:
    kwargs["mmproj"] = mmproj
print(prepare_local_model(target, **kwargs))
"#;
        let output = Command::new(python)
            .arg("-")
            .arg(target)
            .arg(splash_models_dir)
            .arg(draft.map_or_else(|| "".into(), |path| path.to_string_lossy().into_owned()))
            .arg(
                candidate
                    .mmproj
                    .as_deref()
                    .map_or_else(|| "".into(), |path| path.to_string_lossy().into_owned()),
            )
            .env("PYTHONPATH", release)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn();
        let mut child = match output {
            Ok(child) => child,
            Err(error) => return Err(format!("could not start Splash model preparation: {error}")),
        };
        use std::io::Write;
        if let Some(mut stdin) = child.stdin.take() {
            if let Err(error) = stdin.write_all(script.as_bytes()) {
                let _ = child.kill();
                return Err(format!("could not send preparation request: {error}"));
            }
        }
        let output = match child.wait_with_output() {
            Ok(output) => output,
            Err(error) => return Err(format!("Splash model preparation failed: {error}")),
        };
        if !output.status.success() {
            let raw_reason = String::from_utf8_lossy(&output.stderr)
                .trim()
                .lines()
                .last()
                .unwrap_or("model check failed")
                .to_string();
            let reason = raw_reason
                .strip_prefix("install.models.ModelError: ")
                .unwrap_or(&raw_reason)
                .replace("cannot prepare ", "")
                .split_once(": unsupported GGUF model architecture:")
                .map(|(_, architecture)| {
                    format!("Unsupported model architecture: {}", architecture.trim())
                })
                .unwrap_or_else(|| {
                    if raw_reason.len() > 320 {
                        raw_reason[..320].to_string()
                    } else {
                        raw_reason.clone()
                    }
                });
            errors.push(reason);
            continue;
        }
        let model_dir = PathBuf::from(
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .last()
                .unwrap_or_default(),
        );
        let record = fs::read(model_dir.join("model.json"))
            .map_err(|error| format!("prepared model record is missing: {error}"))?;
        let record: serde_json::Value = serde_json::from_slice(&record)
            .map_err(|error| format!("prepared model record is invalid: {error}"))?;
        let family = record
            .get("family")
            .and_then(|value| value.as_str())
            .map(str::to_string);
        if family.is_none() {
            return Err("Splash did not identify the model family".into());
        }
        return Ok(PreparedChoice {
            choice: ModelChoice {
                id: candidate.id.clone(),
                name: candidate.name.clone(),
                family,
                enabled: true,
                reason: None,
                current: false,
            },
            model_dir,
        });
    }
    let mut reason = errors
        .pop()
        .unwrap_or_else(|| "no local model drafter is available".into());
    if reason.len() > 320 {
        reason.truncate(320);
    }
    Err(reason)
}

/// Find local DFlash2 folders in the model library and in installed Splash
/// selections. Draft-only folders can be used here without being listed as
/// selectable target models.
pub fn draft_directories(models_root: &Path, splash_models_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![(models_root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        if depth > 4 {
            continue;
        }
        let Ok(entries) = sorted_entries(&dir) else {
            continue;
        };
        if is_dflash_config(&dir.join("config.json"))
            && entries
                .iter()
                .any(|p| p.extension().is_some_and(|x| x == "safetensors"))
        {
            out.push(dir.clone());
            continue;
        }
        for child in sorted_dirs(&dir).unwrap_or_default() {
            if child
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with('.'))
            {
                continue;
            }
            stack.push((child, depth + 1));
        }
    }
    let installed = splash_models_dir.join(".resolved");
    if let Ok(selections) = sorted_dirs(&installed) {
        for selection in selections {
            let draft = selection.join("draft");
            if is_dflash_config(&draft.join("config.json"))
                && draft.join("model.safetensors").is_file()
            {
                out.push(draft);
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Scan model roots plus two levels of visible child folders. This covers
/// repository/quantization layouts such as `unsloth/Model-GGUF/UD-Q4_K_XL/`
/// without recursively discovering caches and nested drafts.
pub fn discover(models_dir: &Path) -> std::io::Result<Discovery> {
    let mut out = Discovery::default();
    if !models_dir.exists() {
        return Ok(out);
    }

    let mut roots = sorted_dirs(models_dir)?;
    roots.retain(|path| {
        !path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().starts_with('.'))
    });
    for root in roots {
        let name = root
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        match discover_root(&root, &name)? {
            RootResult::Candidates(candidates) => out.candidates.extend(candidates),
            RootResult::DraftOnly => {}
            RootResult::Issue(reason) => out.issues.push(DiscoveryIssue { name, reason }),
            RootResult::Empty => {}
        }
    }
    out.candidates
        .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
    out.issues.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

enum RootResult {
    Candidates(Vec<ModelCandidate>),
    DraftOnly,
    Issue(String),
    Empty,
}

fn discover_root(root: &Path, root_name: &str) -> std::io::Result<RootResult> {
    let mut dirs = vec![root.to_path_buf()];
    for child in sorted_dirs(root)? {
        if child
            .file_name()
            .is_some_and(|name| name.to_string_lossy().starts_with('.'))
        {
            continue;
        }
        dirs.push(child.clone());
        for grandchild in sorted_dirs(&child)? {
            if !grandchild
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with('.'))
            {
                dirs.push(grandchild);
            }
        }
    }
    let mut candidates = Vec::new();
    let mut saw_draft = false;
    let mut saw_modelish = false;

    for dir in dirs {
        let entries = sorted_entries(&dir)?;
        let config_path = dir.join("config.json");
        let is_mlx = config_path.is_file()
            && entries
                .iter()
                .any(|p| p.extension().is_some_and(|x| x == "safetensors"));
        if is_mlx {
            saw_modelish = true;
            if is_dflash_config(&config_path) {
                saw_draft = true;
                continue;
            }
            candidates.push(candidate(
                root,
                root_name,
                &dir,
                root_name,
                ModelSource::ModelDirectory(dir.clone()),
                None,
            ));
        }

        let mut projectors = entries
            .iter()
            .filter(|p| is_projector(p))
            .cloned()
            .collect::<Vec<_>>();
        projectors.sort();
        let mut ggufs = entries
            .into_iter()
            .filter(|p| p.extension().is_some_and(|x| x == "gguf") && !is_projector(p))
            .collect::<Vec<_>>();
        ggufs.sort();
        if ggufs.is_empty() {
            continue;
        }
        saw_modelish = true;
        let groups = group_gguf_parts(ggufs);
        for group in groups {
            let Some(target) = group.first().cloned() else {
                continue;
            };
            let filename = target.file_name().unwrap_or_default().to_string_lossy();
            let stem = split_base(&filename).unwrap_or_else(|| {
                target
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            });
            let mmproj =
                matching_projector(&projectors, &stem).or_else(|| projectors.first().cloned());
            candidates.push(candidate(
                root,
                root_name,
                &dir,
                &stem,
                ModelSource::Gguf(target),
                mmproj,
            ));
        }
    }

    if !candidates.is_empty() {
        return Ok(RootResult::Candidates(candidates));
    }
    if saw_draft && !saw_modelish {
        return Ok(RootResult::DraftOnly);
    }
    if saw_draft {
        return Ok(RootResult::DraftOnly);
    }
    if saw_modelish {
        return Ok(RootResult::Issue(
            "model files were found, but no supported target could be identified".into(),
        ));
    }
    Ok(RootResult::Empty)
}

fn candidate(
    root: &Path,
    root_name: &str,
    source_dir: &Path,
    name: &str,
    source: ModelSource,
    mmproj: Option<PathBuf>,
) -> ModelCandidate {
    let source_path = match &source {
        ModelSource::Gguf(path) => path,
        ModelSource::ModelDirectory(path) => path,
    };
    let relative = source_path.strip_prefix(root).unwrap_or(source_path);
    let key = format!("{root_name}/{}", relative.display());
    let hash = stable_hash(key.as_bytes());
    let safe = format!("{root_name}-{name}")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>();
    ModelCandidate {
        id: format!("local-{safe}-{:08x}", hash as u32),
        name: name.to_string(),
        root: source_dir.to_path_buf(),
        source,
        mmproj,
    }
}

fn sorted_dirs(path: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut out = fs::read_dir(path)?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            entry
                .file_type()
                .ok()
                .filter(|kind| kind.is_dir())
                .map(|_| entry.path())
        })
        .collect::<Vec<_>>();
    out.sort();
    Ok(out)
}

fn sorted_entries(path: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut out = fs::read_dir(path)?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            entry
                .file_type()
                .ok()
                .filter(|kind| kind.is_file() || kind.is_symlink())
                .map(|_| entry.path())
        })
        .collect::<Vec<_>>();
    out.sort();
    Ok(out)
}

fn is_projector(path: &Path) -> bool {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase()
        .starts_with("mmproj")
}

fn matching_projector(projectors: &[PathBuf], target_stem: &str) -> Option<PathBuf> {
    let key = target_stem.to_ascii_lowercase().replace("-gguf", "");
    projectors
        .iter()
        .find(|p| {
            p.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_ascii_lowercase()
                .contains(&key)
        })
        .cloned()
}

fn group_gguf_parts(paths: Vec<PathBuf>) -> Vec<Vec<PathBuf>> {
    let mut groups: Vec<Vec<PathBuf>> = Vec::new();
    for path in paths {
        let stem = path.file_name().unwrap_or_default().to_string_lossy();
        let key = split_base(&stem).unwrap_or_else(|| stem.into_owned());
        if let Some(group) = groups.iter_mut().find(|g| {
            g.first().and_then(|p| p.file_name()).is_some_and(|first| {
                split_base(&first.to_string_lossy())
                    .unwrap_or_else(|| first.to_string_lossy().into_owned())
                    == key
            })
        }) {
            group.push(path);
        } else {
            groups.push(vec![path]);
        }
    }
    groups.sort_by(|a, b| a[0].cmp(&b[0]));
    groups
}

fn split_base(name: &str) -> Option<String> {
    if !name.ends_with(".gguf") {
        return None;
    }
    let marker = name.find("-000")?;
    let suffix = &name[marker..];
    let parts = suffix.strip_suffix(".gguf")?;
    let nums = parts.strip_prefix('-')?.split_once("-of-")?;
    if nums.0.len() != 5
        || nums.1.len() != 5
        || !nums.0.bytes().all(|b| b.is_ascii_digit())
        || !nums.1.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some(name[..marker].to_string())
}

fn is_dflash_config(path: &Path) -> bool {
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    let Ok(json) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    json.get("architectures")
        .and_then(|value| value.as_array())
        .is_some_and(|items| {
            items.iter().any(|value| {
                value
                    .as_str()
                    .is_some_and(|name| name.to_ascii_lowercase().contains("dflash2draft"))
            })
        })
}

fn stable_hash(bytes: &[u8]) -> u64 {
    // FNV-1a: IDs are opaque routing handles, not content-integrity checks.
    bytes.iter().fold(0xcbf29ce484222325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn touch(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn scans_only_top_level_model_roots_and_finds_nested_gguf() {
        let tmp = tempdir().unwrap();
        touch(&tmp.path().join("prime/Inkling-Prime.gguf"), b"gguf");
        touch(
            &tmp.path().join("prime/mmproj-Inkling-BF16.gguf"),
            b"projector",
        );
        touch(&tmp.path().join("prime/nested/deeper/Other.gguf"), b"gguf");
        let found = discover(tmp.path()).unwrap();
        assert_eq!(found.candidates.len(), 1);
        assert_eq!(found.candidates[0].name, "Inkling-Prime");
        assert!(found.candidates[0].id.starts_with("local-prime-"));
        assert_eq!(
            found.candidates[0]
                .mmproj
                .as_deref()
                .unwrap()
                .file_name()
                .unwrap(),
            "mmproj-Inkling-BF16.gguf"
        );
    }

    #[test]
    fn excludes_dflash_only_roots_but_keeps_unsupported_target_for_reason() {
        let tmp = tempdir().unwrap();
        touch(
            &tmp.path().join("draft/config.json"),
            br#"{"architectures":["DFlash2DraftModel"]}"#,
        );
        touch(&tmp.path().join("draft/model.safetensors"), b"draft");
        touch(&tmp.path().join("unknown/Mystery.gguf"), b"target");
        let found = discover(tmp.path()).unwrap();
        assert!(
            found
                .candidates
                .iter()
                .any(|candidate| candidate.name == "Mystery")
        );
        assert!(found.issues.is_empty());
        assert!(
            !found
                .candidates
                .iter()
                .any(|candidate| candidate.root.ends_with("draft"))
        );
    }

    #[test]
    fn groups_split_gguf_parts_and_ignores_projectors() {
        let tmp = tempdir().unwrap();
        touch(&tmp.path().join("split/Model-00001-of-00002.gguf"), b"1");
        touch(&tmp.path().join("split/Model-00002-of-00002.gguf"), b"2");
        touch(&tmp.path().join("split/mmproj-model.gguf"), b"vision");
        let found = discover(tmp.path()).unwrap();
        assert_eq!(found.candidates.len(), 1);
        let ModelSource::Gguf(path) = &found.candidates[0].source else {
            panic!("expected GGUF")
        };
        assert!(path.ends_with("Model-00001-of-00002.gguf"));
    }

    #[test]
    fn identifies_only_the_pinned_qwen4_q4_xl_gguf_candidate() {
        let tmp = tempdir().unwrap();
        touch(
            &tmp.path()
                .join("Qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
            b"part one",
        );
        touch(
            &tmp.path()
                .join("Qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
            b"part two",
        );
        touch(
            &tmp.path()
                .join("Qwen4/Other/Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"),
            b"other quant",
        );
        let found = discover(tmp.path()).unwrap();
        assert_eq!(found.candidates.len(), 2);
        let pinned = found
            .candidates
            .iter()
            .find(|candidate| is_qwen4_q4_xl(candidate))
            .expect("pinned Q4_K_XL candidate should be detected");
        assert!(pinned.name.contains("Q4_K_XL"));
        assert_eq!(
            found
                .candidates
                .iter()
                .filter(|candidate| is_qwen4_q4_xl(candidate))
                .count(),
            1
        );
    }

    #[test]
    fn discovers_qwen4_repository_quant_folder_layout() {
        let tmp = tempdir().unwrap();
        let model = tmp.path().join(
            "unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        );
        touch(&model, b"part one");
        touch(
            &model.with_file_name("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
            b"part two",
        );
        let found = discover(&tmp.path().join("unsloth")).unwrap();
        assert_eq!(found.candidates.len(), 1);
        assert!(is_qwen4_q4_xl(&found.candidates[0]));
        assert_eq!(
            found.candidates[0].root,
            tmp.path().join("unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL")
        );
    }

    #[test]
    fn discovery_is_stable_and_does_not_follow_hidden_roots() {
        let tmp = tempdir().unwrap();
        touch(&tmp.path().join(".resolved/hidden.gguf"), b"gguf");
        touch(&tmp.path().join("visible/Model.gguf"), b"gguf");
        let first = discover(tmp.path()).unwrap();
        let second = discover(tmp.path()).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.candidates.len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn preparation_uses_argument_paths_and_returns_checked_family() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempdir().unwrap();
        let root = tmp.path().join("models");
        touch(&root.join("prime/Prime.gguf"), b"gguf");
        let prepared = tmp.path().join("prepared");
        fs::create_dir_all(&prepared).unwrap();
        touch(
            &prepared.join("model.json"),
            br#"{"family":"Inkling-2-Mini"}"#,
        );
        let fake_python = tmp.path().join("python-fake");
        let script = format!(
            "#!/bin/sh\ncat >/dev/null\nprintf '%s\\n' '{}'\n",
            prepared.display()
        );
        touch(&fake_python, script.as_bytes());
        let mut perms = fs::metadata(&fake_python).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_python, perms).unwrap();
        let candidates = discover(&root).unwrap().candidates;
        let choice = prepare_candidate(
            &fake_python,
            tmp.path(),
            &tmp.path().join("installed"),
            &candidates[0],
            &[tmp.path().join("draft")],
        );
        let choice = choice.unwrap();
        assert_eq!(choice.model_dir, prepared);
        assert_eq!(choice.choice.family.as_deref(), Some("Inkling-2-Mini"));
        assert!(choice.choice.enabled);
    }
}
