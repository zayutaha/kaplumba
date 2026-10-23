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
}

/// Read the current physical footprint and OS process identity for `pid`.
///
/// Peak fields are carried for diagnostics only. They must not be added across
/// processes to form a concurrent aggregate.
pub fn sample_process(pid: u32) -> Result<FootprintSample, SampleError> {
    #[cfg(target_os = "macos")]
    {
        if pid == 0 || pid > libc::c_int::MAX as u32 {
            return Err(SampleError::InvalidPid(pid));
        }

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

        // SAFETY: proc_pid_rusage returned success for the exact versioned
        // rusage_info_v4 buffer passed above.
        let raw = unsafe { raw.assume_init() };
        if raw.ri_uuid.iter().all(|byte| *byte == 0) || raw.ri_proc_start_abstime == 0 {
            return Err(SampleError::InvalidIdentity { pid });
        }
        Ok(FootprintSample {
            identity: ProcessIdentity {
                pid,
                uuid: raw.ri_uuid,
                start_abstime: raw.ri_proc_start_abstime,
            },
            current_bytes: raw.ri_phys_footprint,
            lifetime_peak_bytes: raw.ri_lifetime_max_phys_footprint,
            interval_peak_bytes: raw.ri_interval_max_phys_footprint,
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = pid;
        Err(SampleError::UnsupportedPlatform)
    }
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
        assert!(sample.lifetime_peak_bytes >= sample.current_bytes);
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
