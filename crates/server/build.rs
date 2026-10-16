use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_EMBEDDED_ASSETS");
    if env::var_os("CARGO_FEATURE_EMBEDDED_ASSETS").is_none() {
        return;
    }

    let workspace =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir")).join("../..");
    let dist = workspace.join("web/chat-ui/dist");
    if !dist.join("index.html").is_file() {
        panic!(
            "the `embedded-assets` feature requires a Vite distribution at {}; run `scripts/build-web` first",
            dist.display()
        );
    }
    println!("cargo:rerun-if-changed={}", dist.display());

    let mut files = Vec::new();
    collect_files(&dist, &dist, &mut files);
    files.sort();
    if files.is_empty() {
        panic!("Trunk distribution at {} is empty", dist.display());
    }

    let output = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let generated = output.join("embedded_assets.rs");
    let mut source = String::from("pub static EMBEDDED_ASSETS: &[(&str, &str, &[u8])] = &[\n");
    for (relative, absolute) in files {
        let path = absolute.to_string_lossy();
        source.push_str(&format!(
            "    ({:?}, {:?}, include_bytes!({:?})),\n",
            relative,
            mime_type(&relative),
            path
        ));
        println!("cargo:rerun-if-changed={}", absolute.display());
    }
    source.push_str("];\n");
    fs::write(generated, source).expect("write generated asset table");
}

fn collect_files(root: &Path, directory: &Path, files: &mut Vec<(String, PathBuf)>) {
    let entries = fs::read_dir(directory)
        .unwrap_or_else(|error| panic!("could not read {}: {error}", directory.display()));
    for entry in entries {
        let entry = entry.expect("read dist entry");
        let path = entry.path();
        if path.is_dir() {
            collect_files(root, &path, files);
        } else if path.is_file() {
            let relative = path
                .strip_prefix(root)
                .expect("asset is under dist")
                .to_string_lossy()
                .replace('\\', "/");
            files.push((relative, path));
        }
    }
}

fn mime_type(path: &str) -> &'static str {
    match Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
    {
        "css" => "text/css; charset=utf-8",
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "json" | "webmanifest" => "application/json",
        "png" => "image/png",
        "svg" => "image/svg+xml",
        "wasm" => "application/wasm",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}
