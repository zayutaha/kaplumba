use std::collections::BTreeMap;
use std::time::Duration;

use thiserror::Error;

use crate::FootprintSample;

pub const HARD_LIMIT_BYTES: u64 = 18 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyConfig {
    pub limit_bytes: u64,
    pub max_sample_gap: Duration,
    pub cleanup_grace: Duration,
}

impl PolicyConfig {
    pub const PRODUCTION: Self = Self {
        limit_bytes: HARD_LIMIT_BYTES,
        max_sample_gap: Duration::from_millis(250),
        cleanup_grace: Duration::from_millis(500),
    };

    pub fn validate(self) -> Result<Self, PolicyError> {
        if self.limit_bytes == 0 || self.limit_bytes > HARD_LIMIT_BYTES {
            return Err(PolicyError::InvalidLimit(self.limit_bytes));
        }
        if self.max_sample_gap.is_zero() || self.cleanup_grace.is_zero() {
            return Err(PolicyError::InvalidDeadline);
        }
        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessSample {
    pub sampled_at: Duration,
    pub total_current_bytes: u64,
    pub member_count: usize,
}

impl ProcessSample {
    pub fn from_members(
        sampled_at: Duration,
        members: &[FootprintSample],
    ) -> Result<Self, PolicyError> {
        if members.is_empty() {
            return Err(PolicyError::EmptyProcessSet);
        }
        let mut identities = BTreeMap::new();
        let mut total_current_bytes = 0u64;
        for member in members {
            if identities
                .insert(member.identity.pid, member.identity)
                .is_some()
            {
                return Err(PolicyError::DuplicatePid(member.identity.pid));
            }
            if member.current_bytes == 0 {
                return Err(PolicyError::ZeroFootprint(member.identity.pid));
            }
            total_current_bytes = total_current_bytes
                .checked_add(member.current_bytes)
                .ok_or(PolicyError::AggregateOverflow)?;
        }
        Ok(Self {
            sampled_at,
            total_current_bytes,
            member_count: members.len(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    LimitExceeded {
        observed_bytes: u64,
        limit_bytes: u64,
    },
    MeasurementFailed,
    StaleSample,
    ClockWentBackwards,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Armed,
    Continue,
    AbortAndUnload { reason: StopReason },
    AbortInProgress { reason: StopReason },
    RecoveredUnloaded { reason: StopReason },
    RefuseLoad { reason: StopReason },
    KillModel { reason: StopReason },
}

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum PolicyError {
    #[error("model process set is empty")]
    EmptyProcessSet,
    #[error("PID {0} appears more than once in a sample")]
    DuplicatePid(u32),
    #[error("PID {0} returned zero footprint")]
    ZeroFootprint(u32),
    #[error("combined process footprint overflowed u64")]
    AggregateOverflow,
    #[error("guard limit {0} must be greater than zero and at most 18 GiB")]
    InvalidLimit(u64),
    #[error("sample gap and cleanup grace must be positive")]
    InvalidDeadline,
}

#[derive(Debug, Clone, Copy)]
enum State {
    WaitingForFirstSample,
    Monitoring {
        last_sample_at: Duration,
    },
    Tripped {
        reason: StopReason,
        tripped_at: Duration,
        deadline: Duration,
        unloaded_at: Option<Duration>,
    },
    Recovered {
        reason: StopReason,
    },
    Refused {
        reason: StopReason,
    },
    Killed {
        reason: StopReason,
    },
}

/// Pure strict-limit and fail-closed state machine. Time values are monotonic
/// durations supplied by the supervisor; no wall-clock time is consulted.
#[derive(Debug, Clone, Copy)]
pub struct GuardPolicy {
    config: PolicyConfig,
    state: State,
}

impl GuardPolicy {
    pub fn new(config: PolicyConfig) -> Result<Self, PolicyError> {
        Ok(Self {
            config: config.validate()?,
            state: State::WaitingForFirstSample,
        })
    }

    pub fn observe(&mut self, now: Duration, sample: Result<ProcessSample, ()>) -> Decision {
        match self.state {
            State::WaitingForFirstSample => match sample {
                Ok(sample)
                    if sample.sampled_at <= now
                        && now.saturating_sub(sample.sampled_at) <= self.config.max_sample_gap
                        && sample.total_current_bytes <= self.config.limit_bytes =>
                {
                    self.state = State::Monitoring {
                        last_sample_at: sample.sampled_at,
                    };
                    Decision::Armed
                }
                Ok(sample) if sample.total_current_bytes > self.config.limit_bytes => {
                    let reason = self.limit_reason(sample.total_current_bytes);
                    self.state = State::Refused { reason };
                    Decision::RefuseLoad { reason }
                }
                Ok(sample) => {
                    let reason = if sample.sampled_at > now {
                        StopReason::ClockWentBackwards
                    } else {
                        StopReason::StaleSample
                    };
                    self.state = State::Refused { reason };
                    Decision::RefuseLoad { reason }
                }
                Err(()) => {
                    let reason = StopReason::MeasurementFailed;
                    self.state = State::Refused { reason };
                    Decision::RefuseLoad { reason }
                }
            },
            State::Monitoring { last_sample_at } => {
                let sample = match sample {
                    Ok(sample) => sample,
                    Err(()) => return self.trip(now, StopReason::MeasurementFailed),
                };
                if sample.sampled_at < last_sample_at || now < sample.sampled_at {
                    return self.trip(now, StopReason::ClockWentBackwards);
                }
                if sample.sampled_at.saturating_sub(last_sample_at) > self.config.max_sample_gap
                    || now.saturating_sub(sample.sampled_at) > self.config.max_sample_gap
                {
                    return self.trip(now, StopReason::StaleSample);
                }
                if sample.total_current_bytes > self.config.limit_bytes {
                    return self.trip(now, self.limit_reason(sample.total_current_bytes));
                }
                self.state = State::Monitoring {
                    last_sample_at: sample.sampled_at,
                };
                Decision::Continue
            }
            State::Tripped {
                reason,
                tripped_at,
                deadline,
                unloaded_at,
            } => {
                let sample = sample.ok().filter(|sample| {
                    sample.sampled_at <= now
                        && now.saturating_sub(sample.sampled_at) <= self.config.max_sample_gap
                });
                if let Some(sample) = sample {
                    if sample.sampled_at < tripped_at {
                        return self.finish_trip(now, reason, deadline, unloaded_at, None);
                    }
                    if let Some(unloaded_at) = unloaded_at {
                        if sample.sampled_at >= unloaded_at
                            && sample.total_current_bytes <= self.config.limit_bytes
                        {
                            self.state = State::Recovered { reason };
                            return Decision::RecoveredUnloaded { reason };
                        }
                    }
                }
                self.finish_trip(now, reason, deadline, unloaded_at, sample)
            }
            State::Recovered { reason } => Decision::RecoveredUnloaded { reason },
            State::Refused { reason } => Decision::RefuseLoad { reason },
            State::Killed { reason } => Decision::KillModel { reason },
        }
    }

    /// Acknowledge that the model owner has stopped work and released its model
    /// state. Recovery still requires a later valid under-limit process sample.
    pub fn confirm_unloaded(&mut self, now: Duration) -> Decision {
        match self.state {
            State::Tripped {
                reason,
                tripped_at,
                deadline,
                unloaded_at: _,
            } => {
                if now < tripped_at {
                    return Decision::AbortInProgress { reason };
                }
                self.state = State::Tripped {
                    reason,
                    tripped_at,
                    deadline,
                    unloaded_at: Some(now),
                };
                Decision::AbortInProgress { reason }
            }
            State::Recovered { reason } => Decision::RecoveredUnloaded { reason },
            State::Refused { reason } => Decision::RefuseLoad { reason },
            State::Killed { reason } => Decision::KillModel { reason },
            State::WaitingForFirstSample | State::Monitoring { .. } => Decision::Continue,
        }
    }

    fn trip(&mut self, now: Duration, reason: StopReason) -> Decision {
        let Some(deadline) = now.checked_add(self.config.cleanup_grace) else {
            self.state = State::Killed { reason };
            return Decision::KillModel { reason };
        };
        self.state = State::Tripped {
            reason,
            tripped_at: now,
            deadline,
            unloaded_at: None,
        };
        Decision::AbortAndUnload { reason }
    }

    fn finish_trip(
        &mut self,
        now: Duration,
        reason: StopReason,
        deadline: Duration,
        unloaded_at: Option<Duration>,
        sample: Option<ProcessSample>,
    ) -> Decision {
        if now >= deadline {
            if let (Some(unloaded_at), Some(sample)) = (unloaded_at, sample) {
                if sample.sampled_at >= unloaded_at
                    && sample.total_current_bytes <= self.config.limit_bytes
                {
                    self.state = State::Recovered { reason };
                    return Decision::RecoveredUnloaded { reason };
                }
            }
            self.state = State::Killed { reason };
            return Decision::KillModel { reason };
        }
        Decision::AbortInProgress { reason }
    }

    fn limit_reason(&self, observed_bytes: u64) -> StopReason {
        StopReason::LimitExceeded {
            observed_bytes,
            limit_bytes: self.config.limit_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ProcessIdentity;

    fn member(pid: u32, current_bytes: u64) -> FootprintSample {
        FootprintSample {
            identity: ProcessIdentity {
                pid,
                uuid: [pid as u8; 16],
                start_abstime: u64::from(pid),
            },
            resident_bytes: current_bytes,
            current_bytes,
            lifetime_peak_bytes: current_bytes.saturating_add(100),
            interval_peak_bytes: current_bytes.saturating_add(50),
        }
    }

    fn sample(at_ms: u64, current_bytes: u64) -> ProcessSample {
        ProcessSample::from_members(Duration::from_millis(at_ms), &[member(1, current_bytes)])
            .unwrap()
    }

    fn config(limit_bytes: u64) -> PolicyConfig {
        PolicyConfig {
            limit_bytes,
            max_sample_gap: Duration::from_millis(250),
            cleanup_grace: Duration::from_millis(500),
        }
    }

    fn armed(limit_bytes: u64) -> GuardPolicy {
        let mut policy = GuardPolicy::new(config(limit_bytes)).unwrap();
        assert_eq!(
            policy.observe(Duration::ZERO, Ok(sample(0, 90))),
            Decision::Armed
        );
        policy
    }

    #[test]
    fn strict_threshold_allows_equal_and_trips_one_byte_over() {
        let mut policy = GuardPolicy::new(config(100)).unwrap();
        assert_eq!(
            policy.observe(Duration::ZERO, Ok(sample(0, 100))),
            Decision::Armed
        );
        let mut policy = armed(100);
        assert_eq!(
            policy.observe(Duration::from_millis(10), Ok(sample(10, 101))),
            Decision::AbortAndUnload {
                reason: StopReason::LimitExceeded {
                    observed_bytes: 101,
                    limit_bytes: 100
                }
            }
        );
    }

    #[test]
    fn equal_to_limit_during_monitoring_continues() {
        let mut policy = armed(100);
        assert_eq!(
            policy.observe(Duration::from_millis(10), Ok(sample(10, 100))),
            Decision::Continue
        );
    }

    #[test]
    fn a_sample_gap_trips_even_when_the_new_sample_is_fresh_and_under_limit() {
        let mut policy = armed(100);
        assert_eq!(
            policy.observe(Duration::from_millis(251), Ok(sample(251, 90))),
            Decision::AbortAndUnload {
                reason: StopReason::StaleSample
            }
        );
    }

    #[test]
    fn delayed_delivery_of_an_old_under_limit_sample_trips() {
        let mut policy = armed(100);
        assert_eq!(
            policy.observe(Duration::from_millis(500), Ok(sample(200, 90))),
            Decision::AbortAndUnload {
                reason: StopReason::StaleSample
            }
        );
    }

    #[test]
    fn sample_gap_at_exact_deadline_is_still_valid() {
        let mut policy = armed(100);
        assert_eq!(
            policy.observe(Duration::from_millis(250), Ok(sample(250, 90))),
            Decision::Continue
        );
    }

    #[test]
    fn metric_failure_latches_abort_and_kills_at_the_grace_deadline() {
        let mut policy = armed(100);
        let reason = StopReason::MeasurementFailed;
        assert_eq!(
            policy.observe(Duration::from_millis(10), Err(())),
            Decision::AbortAndUnload { reason }
        );
        assert_eq!(
            policy.observe(Duration::from_millis(509), Ok(sample(509, 90))),
            Decision::AbortInProgress { reason }
        );
        assert_eq!(
            policy.observe(Duration::from_millis(510), Ok(sample(510, 90))),
            Decision::KillModel { reason }
        );
    }

    #[test]
    fn unload_then_a_later_under_limit_sample_recovers_without_resuming_work() {
        let mut policy = armed(100);
        let reason = StopReason::LimitExceeded {
            observed_bytes: 101,
            limit_bytes: 100,
        };
        assert_eq!(
            policy.observe(Duration::from_millis(10), Ok(sample(10, 101))),
            Decision::AbortAndUnload { reason }
        );
        assert_eq!(
            policy.confirm_unloaded(Duration::from_millis(20)),
            Decision::AbortInProgress { reason }
        );
        assert_eq!(
            policy.observe(Duration::from_millis(30), Ok(sample(30, 100))),
            Decision::RecoveredUnloaded { reason }
        );
        assert_eq!(
            policy.observe(Duration::from_millis(40), Ok(sample(40, 90))),
            Decision::RecoveredUnloaded { reason }
        );
    }

    #[test]
    fn a_low_sample_without_unload_does_not_resume_model_work() {
        let mut policy = armed(100);
        let reason = StopReason::LimitExceeded {
            observed_bytes: 101,
            limit_bytes: 100,
        };
        let _ = policy.observe(Duration::from_millis(10), Ok(sample(10, 101)));
        assert_eq!(
            policy.observe(Duration::from_millis(20), Ok(sample(20, 90))),
            Decision::AbortInProgress { reason }
        );
        assert_eq!(
            policy.observe(Duration::from_millis(510), Ok(sample(510, 90))),
            Decision::KillModel { reason }
        );
    }

    #[test]
    fn initial_failure_or_over_limit_refuses_to_load() {
        let mut failed = GuardPolicy::new(config(100)).unwrap();
        assert_eq!(
            failed.observe(Duration::ZERO, Err(())),
            Decision::RefuseLoad {
                reason: StopReason::MeasurementFailed
            }
        );
        let mut too_large = GuardPolicy::new(config(100)).unwrap();
        assert_eq!(
            too_large.observe(Duration::ZERO, Ok(sample(0, 101))),
            Decision::RefuseLoad {
                reason: StopReason::LimitExceeded {
                    observed_bytes: 101,
                    limit_bytes: 100
                }
            }
        );
    }

    #[test]
    fn stale_or_future_first_sample_refuses_to_load() {
        let mut stale = GuardPolicy::new(config(100)).unwrap();
        assert_eq!(
            stale.observe(Duration::from_millis(500), Ok(sample(200, 90))),
            Decision::RefuseLoad {
                reason: StopReason::StaleSample
            }
        );
        let mut future = GuardPolicy::new(config(100)).unwrap();
        assert_eq!(
            future.observe(Duration::from_millis(10), Ok(sample(11, 90))),
            Decision::RefuseLoad {
                reason: StopReason::ClockWentBackwards
            }
        );
    }

    #[test]
    fn cleanup_confirmation_before_trip_is_ignored() {
        let mut policy = armed(100);
        assert_eq!(
            policy.confirm_unloaded(Duration::from_millis(1)),
            Decision::Continue
        );
        let reason = StopReason::LimitExceeded {
            observed_bytes: 101,
            limit_bytes: 100,
        };
        assert_eq!(
            policy.observe(Duration::from_millis(10), Ok(sample(10, 101))),
            Decision::AbortAndUnload { reason }
        );
        assert_eq!(
            policy.confirm_unloaded(Duration::from_millis(9)),
            Decision::AbortInProgress { reason }
        );
        assert_eq!(
            policy.observe(Duration::from_millis(20), Ok(sample(20, 90))),
            Decision::AbortInProgress { reason }
        );
    }

    #[test]
    fn deadline_overflow_fails_closed_with_kill() {
        let mut policy = armed(100);
        let reason = StopReason::MeasurementFailed;
        assert_eq!(
            policy.observe(Duration::MAX, Err(())),
            Decision::KillModel { reason }
        );
    }

    #[test]
    fn clock_regression_trips_and_cannot_be_cleared_by_a_new_reading() {
        let mut policy = GuardPolicy::new(config(100)).unwrap();
        assert_eq!(
            policy.observe(Duration::from_millis(20), Ok(sample(20, 90))),
            Decision::Armed
        );
        let reason = StopReason::ClockWentBackwards;
        assert_eq!(
            policy.observe(Duration::from_millis(30), Ok(sample(19, 90))),
            Decision::AbortAndUnload { reason }
        );
        assert_eq!(
            policy.confirm_unloaded(Duration::from_millis(31)),
            Decision::AbortInProgress { reason }
        );
        assert_eq!(
            policy.observe(Duration::from_millis(32), Ok(sample(32, 90))),
            Decision::RecoveredUnloaded { reason }
        );
    }

    #[test]
    fn aggregate_counts_current_bytes_once_and_rejects_invalid_sets() {
        let set =
            ProcessSample::from_members(Duration::ZERO, &[member(1, 70), member(2, 80)]).unwrap();
        assert_eq!(set.total_current_bytes, 150);
        assert_eq!(set.member_count, 2);
        assert_eq!(
            ProcessSample::from_members(Duration::ZERO, &[]),
            Err(PolicyError::EmptyProcessSet)
        );
        assert_eq!(
            ProcessSample::from_members(Duration::ZERO, &[member(1, 70), member(1, 80)]),
            Err(PolicyError::DuplicatePid(1))
        );
        assert_eq!(
            ProcessSample::from_members(Duration::ZERO, &[member(1, u64::MAX), member(2, 1)]),
            Err(PolicyError::AggregateOverflow)
        );
        assert_eq!(
            ProcessSample::from_members(Duration::ZERO, &[member(1, 0)]),
            Err(PolicyError::ZeroFootprint(1))
        );
    }

    #[test]
    fn cap_is_bounded_and_host_usage_is_not_a_policy_input() {
        assert!(GuardPolicy::new(config(1)).is_ok());
        assert_eq!(
            GuardPolicy::new(config(HARD_LIMIT_BYTES + 1)).unwrap_err(),
            PolicyError::InvalidLimit(HARD_LIMIT_BYTES + 1)
        );
        assert_eq!(
            GuardPolicy::new(config(0)).unwrap_err(),
            PolicyError::InvalidLimit(0)
        );
        let mut policy = GuardPolicy::new(PolicyConfig::PRODUCTION).unwrap();
        let at_limit = sample(0, HARD_LIMIT_BYTES);
        assert_eq!(
            policy.observe(Duration::ZERO, Ok(at_limit)),
            Decision::Armed
        );
    }

    #[test]
    fn lifetime_peaks_are_not_summed_as_a_concurrent_total() {
        let mut left = member(1, 40);
        left.lifetime_peak_bytes = 10_000;
        let mut right = member(2, 50);
        right.lifetime_peak_bytes = 20_000;
        let set = ProcessSample::from_members(Duration::ZERO, &[left, right]).unwrap();
        assert_eq!(set.total_current_bytes, 90);
    }
}
