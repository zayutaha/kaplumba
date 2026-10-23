//! Process footprint sampling and policy support for the model memory guard.
//!
//! The live decision uses process-charged physical footprint, not host memory
//! counters or `ru_maxrss`. Supervisor policy and lifecycle are added in later
//! tasks.

mod platform;
mod policy;
mod runtime;

pub use platform::{FootprintSample, ProcessIdentity, sample_process};
pub use policy::{
    Decision, GuardPolicy, HARD_LIMIT_BYTES, PolicyConfig, PolicyError, ProcessSample, StopReason,
};
pub use runtime::{GuardLease, GuardRuntimeError, GuardStatus, start_guard};
