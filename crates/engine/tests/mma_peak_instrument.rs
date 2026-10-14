use std::collections::HashSet;

const SOURCE: &str = include_str!("../examples/mma_peak.rs");

fn body(source: &str, name: &str) -> String {
    let start = source.find(&format!("kernel void {name}(")).unwrap();
    let rest = &source[start..];
    let end = rest.find('\n').unwrap();
    let after = &rest[end..];
    let end = after
        .find("\nkernel void ")
        .or_else(|| after.find("\n\"#;"))
        .unwrap();
    rest[..end + rest.len() - after.len()].to_string()
}

fn audit(source: &str) -> Result<(), String> {
    for (name, calls, stores) in [
        ("live1", 1, 1),
        ("live2", 2, 2),
        ("live4", 4, 4),
        ("live8", 8, 8),
        ("live16", 16, 16),
        ("live24", 24, 24),
        ("live32", 32, 32),
        ("dead8", 16, 8),
    ] {
        let b = body(source, name);
        let actual = b.matches("MMA(").count();
        if actual != calls {
            return Err(format!(
                "{name}: counted {actual} MMA calls; advertised {calls}"
            ));
        }
        let targets: Vec<_> = b
            .split("simdgroup_store(")
            .skip(1)
            .map(|s| s.split(',').nth(1).unwrap().trim())
            .collect();
        if targets.len() != stores || targets.iter().collect::<HashSet<_>>().len() != stores {
            return Err(format!("{name}: stores overlap or are missing"));
        }
        if !b.contains("(gid >> 5u) * 32u * 64u") {
            return Err(format!("{name}: SIMD groups share output storage"));
        }
    }
    Ok(())
}

#[test]
fn native_rate_counts_and_outputs_are_auditable() {
    audit(SOURCE).unwrap();
}

#[test]
fn instrument_audit_detects_missing_work_and_aliases() {
    let start = SOURCE.find("kernel void live24(").unwrap();
    let end = SOURCE[start..].find("\nkernel void live32(").unwrap() + start;
    let original = &SOURCE[start..end];
    let missing = original.replacen("MMA(e7)", "", 1);
    assert_ne!(missing, original);
    let bad = format!("{}{}{}", &SOURCE[..start], missing, &SOURCE[end..]);
    assert!(audit(&bad).unwrap_err().contains("counted 23 MMA calls"));
    let alias = original.replacen("slots + 23u * 64u", "slots + 0u * 64u", 1);
    assert_ne!(alias, original);
    let bad = format!("{}{}{}", &SOURCE[..start], alias, &SOURCE[end..]);
    assert!(audit(&bad).unwrap_err().contains("stores overlap"));
}
