//! Run one local inference process with a measured physical footprint ceiling.
use kaplumba_memory_guard::{HARD_LIMIT_BYTES, sample_process};
use std::ffi::OsString;
use std::io;
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn request_stop(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

fn run() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: guarded-command LIMIT_BYTES EXECUTABLE [ARG ...]";
    let limit: u64 = args
        .next()
        .and_then(|value| value.into_string().ok())
        .ok_or(usage)?
        .parse()?;
    if !(1..=HARD_LIMIT_BYTES).contains(&limit) {
        return Err("limit exceeds the production memory allowance or is zero".into());
    }
    let executable = args.next().ok_or(usage)?;
    let arguments: Vec<OsString> = args.collect();

    // The handler only sets a flag. The owner reaps the child in the loop.
    unsafe {
        if libc::signal(
            libc::SIGINT,
            request_stop as *const () as libc::sighandler_t,
        ) == libc::SIG_ERR
            || libc::signal(
                libc::SIGTERM,
                request_stop as *const () as libc::sighandler_t,
            ) == libc::SIG_ERR
        {
            return Err(io::Error::last_os_error().into());
        }
    }
    let mut child = Command::new(executable).args(arguments).spawn()?;
    let pid = child.id();
    let mut peak = 0;
    loop {
        if let Some(status) = child.try_wait()? {
            eprintln!("sampled_peak_physical_footprint_bytes={peak}");
            return Ok(ExitCode::from(
                status
                    .code()
                    .and_then(|code| u8::try_from(code).ok())
                    .unwrap_or(1),
            ));
        }
        let reason = if STOP.load(Ordering::Relaxed) {
            Some("interrupted".into())
        } else {
            match sample_process(pid) {
                Ok(sample) => {
                    peak = peak
                        .max(sample.current_bytes)
                        .max(sample.lifetime_peak_bytes);
                    (peak > limit)
                        .then(|| format!("physical footprint {peak} exceeded {limit} bytes"))
                }
                Err(error) => {
                    if let Some(status) = child.try_wait()? {
                        eprintln!("sampled_peak_physical_footprint_bytes={peak}");
                        return Ok(ExitCode::from(
                            status
                                .code()
                                .and_then(|code| u8::try_from(code).ok())
                                .unwrap_or(1),
                        ));
                    }
                    Some(format!("unable to measure model process {pid}: {error}"))
                }
            }
        };
        if let Some(reason) = reason {
            let _ = child.kill();
            child.wait()?;
            return Err(reason.into());
        }
        thread::sleep(Duration::from_millis(50));
    }
}

fn main() -> ExitCode {
    run().unwrap_or_else(|error| {
        eprintln!("{error}");
        ExitCode::FAILURE
    })
}
