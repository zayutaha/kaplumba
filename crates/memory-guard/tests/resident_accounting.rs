#![cfg(target_os = "macos")]

use kaplumba_memory_guard::sample_process;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::AsRawFd;
use std::process::{Child, Command, Stdio};

const CHILD_MODE: &str = "KAPLUMBA_RESIDENT_PROBE_CHILD";
const PAGE_MIB: usize = 64;

struct KillOnDrop(Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

#[test]
fn sample_process_counts_touched_anonymous_and_clean_file_pages() {
    if std::env::var_os(CHILD_MODE).is_some() {
        resident_probe_child();
        return;
    }

    let mut child = KillOnDrop(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sample_process_counts_touched_anonymous_and_clean_file_pages",
                "--nocapture",
            ])
            .env(CHILD_MODE, "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap(),
    );
    let mut output = BufReader::new(child.0.stdout.take().unwrap());
    let mut line = String::new();
    loop {
        line.clear();
        output.read_line(&mut line).unwrap();
        if line.starts_with("PID ") {
            break;
        }
        assert!(
            !line.is_empty(),
            "probe child exited before announcing its PID"
        );
    }
    let pid: u32 = line.trim().strip_prefix("PID ").unwrap().parse().unwrap();
    let before = sample_process(pid).unwrap();

    writeln!(child.0.stdin.as_mut().unwrap(), "allocate").unwrap();
    line.clear();
    output.read_line(&mut line).unwrap();
    assert!(line.starts_with("READY "), "probe child output: {line:?}");
    let after = sample_process(pid).unwrap();

    let vmmap = Command::new("/usr/bin/vmmap")
        .args(["-summary", &pid.to_string()])
        .output()
        .unwrap();
    let footprint = Command::new("/usr/bin/footprint")
        .args(["-p", &pid.to_string()])
        .output()
        .unwrap();
    assert!(
        vmmap.status.success(),
        "vmmap failed: {}",
        String::from_utf8_lossy(&vmmap.stderr)
    );
    assert!(
        footprint.status.success(),
        "footprint failed: {}",
        String::from_utf8_lossy(&footprint.stderr)
    );
    let vmmap_text = String::from_utf8_lossy(&vmmap.stdout);
    let footprint_text = String::from_utf8_lossy(&footprint.stdout);
    let vmmap_total = vmmap_text
        .lines()
        .find(|line| line.trim_start().starts_with("TOTAL"));
    let footprint_total = footprint_text
        .lines()
        .find(|line| line.trim_end().ends_with("TOTAL"));
    println!("probe_pid={pid}");
    println!("charged_before_bytes={}", before.current_bytes);
    println!("charged_after_bytes={}", after.current_bytes);
    println!("resident_counter_before_bytes={}", before.resident_bytes);
    println!("resident_counter_after_bytes={}", after.resident_bytes);
    println!("vmmap_total={}", vmmap_total.unwrap_or("missing"));
    for line in footprint_text
        .lines()
        .filter(|line| line.contains("TOTAL") || line.contains("Clean") || line.contains("Dirty"))
    {
        println!("footprint: {}", line.trim());
    }

    let expected_minimum = (PAGE_MIB * 2 * 1024 * 1024 * 3 / 4) as u64;
    let resident_increase = after.resident_bytes.saturating_sub(before.resident_bytes);
    assert!(
        resident_increase >= expected_minimum,
        "resident counter grew by {resident_increase} bytes, expected at least {expected_minimum} bytes for 64 MiB anonymous + 64 MiB clean-file pages"
    );
    assert!(vmmap_total.is_some(), "vmmap did not report a TOTAL row");
    let footprint_columns: Vec<_> = footprint_total
        .expect("footprint did not report a TOTAL row")
        .split_whitespace()
        .collect();
    assert!(
        footprint_columns.len() >= 3,
        "footprint TOTAL row had an unexpected shape: {footprint_columns:?}"
    );
    assert!(
        parse_footprint_size(footprint_columns[0], footprint_columns[1]) >= (PAGE_MIB / 2) as u64,
        "footprint did not report the touched anonymous pages as dirty: {footprint_total:?}"
    );
    assert!(
        parse_footprint_size(footprint_columns[2], footprint_columns[3]) >= (PAGE_MIB / 2) as u64,
        "footprint did not report the touched file mapping as clean: {footprint_total:?}"
    );

    writeln!(child.0.stdin.as_mut().unwrap(), "exit").unwrap();
    let mut trailing = Vec::new();
    output.read_to_end(&mut trailing).unwrap();
    drop(output);
    let status = child.0.wait().unwrap();
    assert!(status.success(), "probe child exited with {status}");
}

fn parse_footprint_size(value: &str, unit: &str) -> u64 {
    let value: f64 = value.parse().unwrap();
    let scale = match unit {
        "B" => 1.0,
        "KB" => 1024.0,
        "MB" => 1024.0 * 1024.0,
        "GB" => 1024.0 * 1024.0 * 1024.0,
        "TB" => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        _ => panic!("unsupported footprint unit: {unit}"),
    };
    (value * scale) as u64
}

fn resident_probe_child() {
    const BYTES: usize = PAGE_MIB * 1024 * 1024;
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "PID {}", std::process::id()).unwrap();
    stdout.flush().unwrap();
    let mut input = String::new();
    std::io::stdin().read_line(&mut input).unwrap();

    let anon = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            BYTES,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert_ne!(anon, libc::MAP_FAILED);
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize };
    for offset in (0..BYTES).step_by(page_size) {
        unsafe { (anon.cast::<u8>().add(offset)).write_volatile(0x5a) };
    }

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "kaplumba-resident-probe-{}-{nonce}",
        std::process::id()
    ));
    let mut file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let page = vec![0x35; page_size];
    for _ in 0..(BYTES / page_size) {
        file.write_all(&page).unwrap();
    }
    file.sync_all().unwrap();
    let mapped_file = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            BYTES,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        )
    };
    assert_ne!(mapped_file, libc::MAP_FAILED);
    for offset in (0..BYTES).step_by(page_size) {
        let value = unsafe { mapped_file.cast::<u8>().add(offset).read_volatile() };
        std::hint::black_box(value);
    }

    writeln!(stdout, "READY {BYTES}").unwrap();
    stdout.flush().unwrap();
    input.clear();
    std::io::stdin().read_line(&mut input).unwrap();

    unsafe {
        libc::munmap(mapped_file, BYTES);
        libc::munmap(anon, BYTES);
    }
    drop(file);
    std::fs::remove_file(path).unwrap();
}
