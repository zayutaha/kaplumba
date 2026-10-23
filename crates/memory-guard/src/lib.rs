//! Process footprint sampling and policy support for the model memory guard.
//!
//! The live decision uses process-charged physical footprint, not host memory
//! counters or `ru_maxrss`. Supervisor policy and lifecycle are added in later
//! tasks.

mod platform;

pub use platform::{FootprintSample, ProcessIdentity, sample_process};
