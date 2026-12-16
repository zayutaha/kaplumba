use std::fmt;

use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProcessIdentity {
    pub pid: u32,
    pub uuid: [u8; 16],
    pub start_abstime: u64,
}

impl fmt::Display for ProcessIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "pid={} uuid={} start_abstime={}",
            self.pid,
            self.uuid
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
            self.start_abstime
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FootprintSample {
    pub identity: ProcessIdentity,
    /// Process resident bytes from PROC_PIDTASKINFO, including clean mappings.
    pub resident_bytes: u64,
    /// Legacy charged-footprint field; use `resident_bytes` for a memory cap.
    pub current_bytes: u64,
    pub lifetime_peak_bytes: u64,
    pub interval_peak_bytes: u64,
}

#[derive(Debug, Error)]
pub enum SampleError {
    #[error("process id {0} cannot be represented by macOS proc_pid_rusage")]
    InvalidPid(u32),
    #[error("live per-process physical footprint is supported only on macOS")]
    UnsupportedPlatform,
    #[error("proc_pid_rusage failed for PID {pid}: {source}")]
    Os {
        pid: u32,
        #[source]
        source: std::io::Error,
    },
    #[error("process {pid} has no valid start identity")]
    InvalidIdentity { pid: u32 },
    #[error("proc_pidinfo failed for PID {pid}: {source}")]
    TaskInfoOs {
        pid: u32,
        #[source]
        source: std::io::Error,
    },
    #[error("proc_pidinfo returned {actual} bytes for PID {pid}; expected {expected}")]
    ShortTaskInfo {
        pid: u32,
        actual: i32,
        expected: i32,
    },
    #[error("process id {pid} changed while it was being sampled")]
    ProcessChanged { pid: u32 },
    #[error("process {pid} reported zero resident bytes")]
    InvalidResident { pid: u32 },
}

/// Read task resident bytes, charged physical footprint, and OS identity for `pid`.
///
/// Peak fields are carried for diagnostics only. They must not be added across
/// processes to form a concurrent aggregate.
pub fn sample_process(pid: u32) -> Result<FootprintSample, SampleError> {
    #[cfg(target_os = "macos")]
    {
        if pid == 0 || pid > libc::c_int::MAX as u32 {
            return Err(SampleError::InvalidPid(pid));
        }

        let (identity_before, _, _, _) = read_rusage(pid)?;
        let mut task = std::mem::MaybeUninit::<libc::proc_taskinfo>::zeroed();
        let expected = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
        let actual = unsafe {
            libc::proc_pidinfo(
                pid as libc::c_int,
                libc::PROC_PIDTASKINFO,
                0,
                task.as_mut_ptr().cast(),
                expected,
            )
        };
        if actual < 0 {
            return Err(SampleError::TaskInfoOs {
                pid,
                source: std::io::Error::last_os_error(),
            });
        }
        if actual != expected {
            return Err(SampleError::ShortTaskInfo {
                pid,
                actual,
                expected,
            });
        }
        // SAFETY: proc_pidinfo returned exactly the SDK proc_taskinfo size.
        let task = unsafe { task.assume_init() };
        let resident_bytes = task.pti_resident_size;
        if resident_bytes == 0 {
            return Err(SampleError::InvalidResident { pid });
        }
        let (identity, charged_bytes, lifetime_peak_bytes, interval_peak_bytes) = read_rusage(pid)?;
        if identity != identity_before {
            return Err(SampleError::ProcessChanged { pid });
        }
        Ok(FootprintSample {
            identity,
            resident_bytes,
            current_bytes: charged_bytes,
            lifetime_peak_bytes,
            interval_peak_bytes,
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = pid;
        Err(SampleError::UnsupportedPlatform)
    }
}

#[cfg(target_os = "macos")]
fn read_rusage(pid: u32) -> Result<(ProcessIdentity, u64, u64, u64), SampleError> {
    let mut raw = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    let result = unsafe {
        libc::proc_pid_rusage(
            pid as libc::c_int,
            libc::RUSAGE_INFO_V4,
            raw.as_mut_ptr().cast::<libc::rusage_info_t>(),
        )
    };
    if result != 0 {
        return Err(SampleError::Os {
            pid,
            source: std::io::Error::last_os_error(),
        });
    }
    // SAFETY: proc_pid_rusage returned success for the exact versioned buffer.
    let raw = unsafe { raw.assume_init() };
    if raw.ri_uuid.iter().all(|byte| *byte == 0) || raw.ri_proc_start_abstime == 0 {
        return Err(SampleError::InvalidIdentity { pid });
    }
    Ok((
        ProcessIdentity {
            pid,
            uuid: raw.ri_uuid,
            start_abstime: raw.ri_proc_start_abstime,
        },
        raw.ri_phys_footprint,
        raw.ri_lifetime_max_phys_footprint,
        raw.ri_interval_max_phys_footprint,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn current_process_sample_has_identity_and_sane_footprint() {
        let sample = sample_process(std::process::id()).unwrap();
        assert_eq!(sample.identity.pid, std::process::id());
        assert_ne!(sample.identity.uuid, [0; 16]);
        assert!(sample.identity.start_abstime > 0);
        assert!(sample.current_bytes > 0);
        assert!(sample.resident_bytes > 0);
        assert!(sample.lifetime_peak_bytes > 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn process_footprint_tracks_touched_metal_shared_memory() {
        const BYTES: usize = 32 * 1024 * 1024;
        let before = sample_process(std::process::id()).unwrap();
        let device = metal::Device::system_default().expect("Metal device");
        let buffer = device.new_buffer(BYTES as u64, metal::MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::write_bytes(buffer.contents().cast::<u8>(), 0x5a, BYTES);
        }
        let after = sample_process(std::process::id()).unwrap();
        let increase = after.current_bytes.saturating_sub(before.current_bytes);
        assert!(
            increase >= BYTES as u64 / 2,
            "touched {BYTES} Metal bytes but process footprint rose by {increase} bytes"
        );
        std::hint::black_box(buffer);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn failed_pid_lookup_is_not_reported_as_zero_usage() {
        let error = sample_process(0).unwrap_err();
        assert!(matches!(error, SampleError::InvalidPid(0)));

        let error = sample_process(libc::c_int::MAX as u32).unwrap_err();
        assert!(matches!(error, SampleError::Os { .. }));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn unsupported_platform_fails_closed() {
        assert!(matches!(
            sample_process(std::process::id()),
            Err(SampleError::UnsupportedPlatform)
        ));
    }
}
