use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use std::{panic, panic::AssertUnwindSafe};

use thiserror::Error;

use crate::platform::sample_process;
use crate::{Decision, FootprintSample, GuardPolicy, PolicyConfig, ProcessSample, StopReason};

const STATUS_ARMED: u8 = 0;
const STATUS_ABORTED: u8 = 1;
const STATUS_FATAL: u8 = 2;
const STATUS_UNLOADED: u8 = 3;

struct Shared {
    status: AtomicU8,
    current_bytes: AtomicU64,
    reason: Mutex<Option<StopReason>>,
    unloaded: AtomicBool,
    shutdown: AtomicBool,
}

impl Shared {
    fn new(current_bytes: u64) -> Self {
        Self {
            status: AtomicU8::new(STATUS_ARMED),
            current_bytes: AtomicU64::new(current_bytes),
            reason: Mutex::new(None),
            unloaded: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
        }
    }

    fn trip(&self, reason: StopReason) {
        if self
            .status
            .compare_exchange(
                STATUS_ARMED,
                STATUS_ABORTED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            if let Ok(mut slot) = self.reason.lock() {
                *slot = Some(reason);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardStatus {
    Armed {
        current_bytes: u64,
    },
    Aborted {
        current_bytes: u64,
        reason: StopReason,
    },
    Fatal {
        current_bytes: u64,
        reason: StopReason,
    },
    Unloaded {
        current_bytes: u64,
        reason: Option<StopReason>,
    },
}

#[derive(Debug, Error)]
pub enum GuardRuntimeError {
    #[error("initial model process footprint could not be read: {0}")]
    InitialSample(String),
    #[error("initial model process footprint {observed} exceeds cap {limit}")]
    InitialOverLimit { observed: u64, limit: u64 },
    #[error("initial model process footprint is invalid: {0}")]
    InitialInvalid(String),
    #[error("invalid guard policy: {0}")]
    Policy(#[from] crate::PolicyError),
    #[error("could not start model memory monitor thread: {0}")]
    Spawn(#[source] std::io::Error),
}

/// A live attachment for one model load. Drop only after model fields have
/// been released; `TextModel` stores this as its final field.
pub struct GuardLease {
    shared: Arc<Shared>,
    monitor: Option<JoinHandle<()>>,
}

impl GuardLease {
    pub fn status(&self) -> GuardStatus {
        let current_bytes = self.shared.current_bytes.load(Ordering::Acquire);
        let reason = self.shared.reason.lock().ok().and_then(|slot| *slot);
        match self.shared.status.load(Ordering::Acquire) {
            STATUS_ARMED => GuardStatus::Armed { current_bytes },
            STATUS_ABORTED => GuardStatus::Aborted {
                current_bytes,
                reason: reason.unwrap_or(StopReason::MeasurementFailed),
            },
            STATUS_FATAL => GuardStatus::Fatal {
                current_bytes,
                reason: reason.unwrap_or(StopReason::MeasurementFailed),
            },
            _ => GuardStatus::Unloaded {
                current_bytes,
                reason,
            },
        }
    }

    /// Called at model-owner safe points. A trip is sticky; this lease cannot
    /// be re-armed after abort.
    pub fn check(&self) -> Result<(), GuardStatus> {
        match self.status() {
            GuardStatus::Armed { .. } => Ok(()),
            stopped => Err(stopped),
        }
    }
}

impl Drop for GuardLease {
    fn drop(&mut self) {
        self.shared.unloaded.store(true, Ordering::Release);
        if self.shared.status.load(Ordering::Acquire) == STATUS_ARMED {
            self.shared.shutdown.store(true, Ordering::Release);
        }
        if let Some(monitor) = self.monitor.take() {
            let _ = monitor.join();
        }
    }
}

/// Start the current-process guard. The initial live sample is synchronous, so
/// model loading cannot proceed if telemetry is unavailable or already over
/// the selected (never production-raised) ceiling.
pub fn start_guard(config: PolicyConfig) -> Result<GuardLease, GuardRuntimeError> {
    let config = config.validate()?;
    let pid = std::process::id();
    let initial =
        sample_process(pid).map_err(|error| GuardRuntimeError::InitialSample(error.to_string()))?;
    validate_initial_sample(config, initial)?;
    let initial_bytes = initial.current_bytes;
    let shared = Arc::new(Shared::new(initial_bytes));
    let monitor_shared = Arc::clone(&shared);
    let monitor = thread::Builder::new()
        .name("model-memory-guard".to_owned())
        .spawn(move || {
            let panic_state = Arc::clone(&monitor_shared);
            if panic::catch_unwind(AssertUnwindSafe(|| {
                monitor_loop(monitor_shared, config, initial)
            }))
            .is_err()
            {
                panic_state.trip(StopReason::MeasurementFailed);
                panic_state.status.store(STATUS_FATAL, Ordering::Release);
                terminate_self();
            }
        })
        .map_err(GuardRuntimeError::Spawn)?;
    Ok(GuardLease {
        shared,
        monitor: Some(monitor),
    })
}

fn validate_initial_sample(
    config: PolicyConfig,
    initial: FootprintSample,
) -> Result<(), GuardRuntimeError> {
    if initial.current_bytes > config.limit_bytes {
        return Err(GuardRuntimeError::InitialOverLimit {
            observed: initial.current_bytes,
            limit: config.limit_bytes,
        });
    }
    let sample = ProcessSample::from_members(Duration::ZERO, &[initial])
        .map_err(|error| GuardRuntimeError::InitialInvalid(error.to_string()))?;
    let mut policy = GuardPolicy::new(config)?;
    match policy.observe(Duration::ZERO, Ok(sample)) {
        Decision::Armed => Ok(()),
        other => Err(GuardRuntimeError::InitialInvalid(format!(
            "initial policy returned {other:?}"
        ))),
    }
}

fn monitor_loop(shared: Arc<Shared>, config: PolicyConfig, initial: FootprintSample) {
    let started = Instant::now();
    let mut policy = match GuardPolicy::new(config) {
        Ok(policy) => policy,
        Err(_) => {
            shared.trip(StopReason::MeasurementFailed);
            terminate_self();
        }
    };
    let initial_sample = ProcessSample::from_members(Duration::ZERO, &[initial]).map_err(|_| ());
    if !matches!(
        policy.observe(Duration::ZERO, initial_sample),
        Decision::Armed
    ) {
        shared.trip(StopReason::MeasurementFailed);
        terminate_self();
    }
    let cadence = Duration::from_millis(100);
    let mut last_tick = Instant::now();
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            shared.status.store(STATUS_UNLOADED, Ordering::Release);
            return;
        }
        let now = started.elapsed();
        let sample = sample_process(std::process::id())
            .map_err(|_| ())
            .and_then(|footprint| {
                shared
                    .current_bytes
                    .store(footprint.current_bytes, Ordering::Release);
                ProcessSample::from_members(now, &[footprint]).map_err(|_| ())
            });
        let decision = policy.observe(now, sample);
        match decision {
            Decision::Armed | Decision::Continue => {}
            Decision::AbortAndUnload { reason } | Decision::RefuseLoad { reason } => {
                shared.trip(reason);
            }
            Decision::AbortInProgress { reason } => {
                shared.trip(reason);
                if shared.unloaded.load(Ordering::Acquire) {
                    let _ = policy.confirm_unloaded(now);
                }
            }
            Decision::RecoveredUnloaded { reason } => {
                if shared.unloaded.load(Ordering::Acquire) {
                    *shared.reason.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason);
                    shared.status.store(STATUS_UNLOADED, Ordering::Release);
                    return;
                }
            }
            Decision::KillModel { reason } => {
                *shared.reason.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason);
                shared.status.store(STATUS_FATAL, Ordering::Release);
                terminate_self();
            }
        }
        let elapsed = last_tick.elapsed();
        if elapsed < cadence {
            thread::sleep(cadence - elapsed);
        }
        last_tick = Instant::now();
    }
}

fn terminate_self() -> ! {
    #[cfg(target_os = "macos")]
    unsafe {
        libc::kill(libc::getpid(), libc::SIGKILL);
    }
    #[cfg(not(target_os = "macos"))]
    std::process::abort();
    loop {
        thread::park();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;
    use std::process::Command;

    fn footprint(current_bytes: u64) -> FootprintSample {
        FootprintSample {
            identity: crate::ProcessIdentity {
                pid: std::process::id(),
                uuid: [7; 16],
                start_abstime: 1,
            },
            resident_bytes: current_bytes,
            current_bytes,
            lifetime_peak_bytes: current_bytes,
            interval_peak_bytes: current_bytes,
        }
    }

    #[test]
    fn invalid_initial_footprint_refuses_guard_before_monitor_starts() {
        let error = validate_initial_sample(PolicyConfig::PRODUCTION, footprint(0)).unwrap_err();
        assert!(matches!(error, GuardRuntimeError::InitialInvalid(_)));
    }

    #[test]
    fn initially_over_limit_footprint_refuses_guard_before_monitor_starts() {
        let config = PolicyConfig {
            limit_bytes: 1,
            ..PolicyConfig::PRODUCTION
        };
        let error = validate_initial_sample(config, footprint(2)).unwrap_err();
        assert!(matches!(
            error,
            GuardRuntimeError::InitialOverLimit {
                observed: 2,
                limit: 1
            }
        ));
    }

    #[test]
    fn monitor_self_kill_does_not_kill_parent() {
        const CHILD: &str = "KAPLUMBA_GUARD_SELF_KILL_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let baseline = sample_process(std::process::id()).unwrap().current_bytes;
            let config = PolicyConfig {
                limit_bytes: baseline.saturating_add(2 * 1024 * 1024),
                ..PolicyConfig::PRODUCTION
            };
            let _lease = start_guard(config).unwrap();
            let mut allocations = vec![0u8; 128 * 1024 * 1024];
            for index in (0..allocations.len()).step_by(4096) {
                allocations[index] = 1;
            }
            loop {
                std::hint::black_box(&allocations);
                thread::sleep(Duration::from_millis(10));
            }
        }

        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "runtime::tests::monitor_self_kill_does_not_kill_parent",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .spawn()
            .unwrap();
        let status = child.wait().unwrap();
        assert_eq!(
            status.signal(),
            Some(libc::SIGKILL),
            "child status: {status}"
        );
        assert_eq!(unsafe { libc::kill(libc::getpid(), 0) }, 0);
    }

    #[test]
    fn dropping_an_armed_guard_stops_monitor_without_terminating_process() {
        let lease = start_guard(PolicyConfig::PRODUCTION).unwrap();
        assert!(matches!(lease.status(), GuardStatus::Armed { .. }));
        drop(lease);
        assert_eq!(unsafe { libc::kill(libc::getpid(), 0) }, 0);
    }
}
