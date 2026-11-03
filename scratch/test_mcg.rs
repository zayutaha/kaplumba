fn main() {
    println!("Testing MCG arithmetic...");
    let m = 0xCBAC1FEDu32;
    // Check if any bit identities hold across all 16-bit inputs
    let mut diff_count = 0;
    for s in 0..=65535u32 {
        let val_orig = (s.wrapping_mul(m)) & 0x8fff8fff;
        // Test properties
        let lo_s = s & 0xffff;
        // What is val_orig?
        let val_test = (lo_s.wrapping_mul(m)) & 0x8fff8fff;
        if val_orig != val_test {
            diff_count += 1;
        }
    }
    println!("Diffs: {}", diff_count);
}
