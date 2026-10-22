use std::ffi::c_void;

use metal::{
    Buffer, CommandBuffer, CommandBufferRef, CommandQueue, ComputeCommandEncoder,
    ComputePipelineState, MTLCommandBufferStatus, MTLSize,
};

use crate::exl3::KernelError;

/// A buffer plus the byte offset of a tensor inside it.
///
/// Zero-copy weights are bound over a whole shard mapping, so a tensor can start
/// at an arbitrary (non-Metal-aligned) offset within the bound range.
#[derive(Clone, Copy)]
pub struct TensorRef<'a> {
    pub buffer: &'a Buffer,
    pub offset: u64,
}

impl<'a> TensorRef<'a> {
    pub fn new(buffer: &'a Buffer, offset: u64) -> Self {
        Self { buffer, offset }
    }
}

/// A reusable Metal compute command encoder.
///
/// The per-op execution path used during bring-up created, committed, and waited
/// on a command buffer for every kernel, which forced a full CPU/GPU sync per op
/// (~1200 per generated token). `MetalEncoder` lets a caller batch many dispatches
/// into a single command buffer and sync once, which is the dominant throughput
/// win for decode.
///
/// Dispatches encoded into one encoder execute in order and their memory writes
/// are visible to subsequent dispatches, so buffers may be reused as ping-pong
/// scratch within a single batch.
///
/// # Command buffers and encoders are owned handles
///
/// `-[MTLCommandQueue commandBuffer]` and `-[MTLCommandBuffer
/// computeCommandEncoder]` are *not* `new`-prefixed in Objective-C: they hand
/// back an object already added to the autorelease pool
/// (<https://github.com/gfx-rs/metal-rs/issues/128>, and the doc comments
/// metal-rs puts on those two methods). The `&CommandBufferRef` metal-rs returns
/// therefore owns nothing — the only thing keeping the object alive is that this
/// process never drains a pool. Storing the borrowed reference is a promise that
/// nothing ever will, so this type stores the *owned* handles instead
/// (`metal::CommandBuffer` / `metal::ComputeCommandEncoder`). metal-rs builds
/// those with `foreign_type! { fn clone = obj_clone }`, i.e. `Clone`/`ToOwned`
/// send `retain` and `Drop` sends `release` (`metal-0.33.0/src/lib.rs:180-182,
/// 620-627`), so the retain/release pair is the crate's own mechanism rather
/// than hand-rolled FFI. The `From<$owned> for $parent` impls do *not* retain,
/// correctly: they move a reference, they do not copy one.
///
/// Retaining is a precondition for ever draining the pool, not a substitute for
/// it: the pool still holds a pending release, so the bytes are only returned
/// when the pool is drained. What owning the handle buys is that draining can
/// no longer dangle a `&CommandBufferRef` this type is still using.
pub struct MetalEncoder<'q> {
    command_buffer: CommandBuffer,
    encoder: ComputeCommandEncoder,
    /// Kept so `flush_and_wait` can start a fresh command buffer; a compute
    /// encoder cannot be used after `end_encoding`.
    queue: &'q CommandQueue,
    /// Committed-but-unfinished command buffers, oldest first, bounded by
    /// `MAX_IN_FLIGHT`. Waiting on the oldest when the window overflows is what
    /// applies back-pressure: the GPU is never starved, and the host is never
    /// allowed to queue without limit.
    in_flight: Vec<CommandBuffer>,
    /// Rolled command buffers held back until the caller has staged any shared
    /// host input they read. Used only for sparse-embedding decode steps.
    deferred: Vec<CommandBuffer>,
    defer_submissions: bool,
    deferred_inputs_staged: bool,
    /// Encoded dispatches in the current command buffer. A buffer is committed
    /// once it reaches `MAX_DISPATCHES_PER_BUFFER`.
    dispatches: u32,
    /// Every dispatch encoded over this encoder's lifetime, across all command
    /// buffers. `dispatches` is reset by `rearm`, so it cannot answer "how many
    /// dispatches did this forward issue" -- which is the number a fusion is
    /// measured against, since each dispatch costs a launch plus an inter-
    /// dispatch bubble. Exposed by [`Self::dispatches_encoded`].
    dispatches_total: usize,
    /// Whether `encoder` has been ended. Every path that ends it goes through
    /// [`Self::end`], so this cannot drift from reality, and [`Drop`] uses it to
    /// end an encoder that an error path left open — which Metal traps on.
    ended: bool,
    /// Command buffers created over this encoder's lifetime, including the one
    /// currently being encoded into. Rolling bounds this at
    /// `dispatches_total / MAX_DISPATCHES_PER_BUFFER` regardless of how much
    /// work the caller encodes; [`Self::command_buffers_created`] exposes it.
    command_buffers: usize,
    /// Committed, un-waited, labelled buffers kept only to read their GPU
    /// timestamps, in commit order. Populated by [`Self::commit_stamped`] and
    /// drained by [`Self::take_gpu_stamps`]. It is deliberately *not* bounded
    /// by `MAX_IN_FLIGHT`: a profiling caller submits a handful of phase
    /// boundaries per forward and reads them all at the end, and an unbounded
    /// list of already-committed buffers costs no GPU memory (a finished
    /// buffer releases its resources).
    stamped: Vec<(String, CommandBuffer)>,
    max_dispatches: u32,
    gpu_timing_enabled: bool,
    completed_gpu_timing: GpuExecutionSummary,
    internal_wait_ms: f64,
}

/// `MTLCommandBuffer` GPU timestamps, which metal-rs 0.33 does not bind even
/// though the Metal SDK has exposed them since macOS 10.15. The Objective-C
/// selectors are `GPUStartTime` / `GPUEndTime` (upper-case `GPU`; Swift
/// imports them as `gpuStartTime` / `gpuEndTime`) and both return an
/// `NSTimeInterval`, i.e. a `double`.
///
/// Both are **undefined until the command buffer has completed** — before that
/// Metal returns garbage, not zero — so read them only after
/// `wait_until_completed`. The values are seconds on a fixed GPU timeline
/// (not a Unix epoch and not host wall clock), so only differences between two
/// timestamps are meaningful.
pub trait CommandBufferGpuTiming {
    /// Seconds on the GPU timeline at which this buffer began executing.
    fn gpu_start_time(&self) -> f64;
    /// Seconds on the GPU timeline at which this buffer finished executing.
    fn gpu_end_time(&self) -> f64;
}

// `msg_send!` expands through objc's `sel_impl!`, which contains a
// `cfg(feature = "cargo-clippy")` written for the objc crate's own lint setup.
// The check-cfg pass evaluates that against *this* crate, and for a cfg coming
// from an external macro the lint level of the macro's own crate wins, so no
// local `allow` silences it. Registering the selector through the runtime
// function and calling the same `__send_message` that `msg_send!` expands to
// keeps the FFI identical and the build clean.
mod gpu_time {
    use std::ffi::CStr;

    use metal::CommandBufferRef;
    use metal::objc::__send_message;
    use metal::objc::runtime::{Sel, sel_registerName};

    use super::CommandBufferGpuTiming;

    /// `NSTimeInterval` is a `double`, so the message returns one `f64`.
    fn seconds(buffer: &CommandBufferRef, selector: &CStr) -> f64 {
        let selector: Sel = unsafe { sel_registerName(selector.as_ptr()) };
        let (seconds,): (f64,) = unsafe { __send_message(buffer, selector, ()) }
            .expect("GPUStartTime/GPUEndTime message");
        seconds
    }

    impl CommandBufferGpuTiming for CommandBufferRef {
        fn gpu_start_time(&self) -> f64 {
            seconds(self, c"GPUStartTime")
        }

        fn gpu_end_time(&self) -> f64 {
            seconds(self, c"GPUEndTime")
        }
    }
}

/// One measured command buffer, from the GPU's own clock.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuStamp {
    /// The label passed to [`MetalEncoder::commit_stamped`].
    pub label: String,
    /// GPU-timeline seconds at which the buffer started executing.
    pub start_s: f64,
    /// GPU-timeline seconds at which the buffer finished executing.
    pub end_s: f64,
    /// `end_s - start_s`: time the GPU spent executing this buffer. This is
    /// the meaningful number — it is the buffer's own cost, measured on the
    /// GPU clock, independent of what the host was doing.
    pub own_ms: f64,
    /// `start_s - previous stamp's end_s`: time the GPU sat idle between this
    /// buffer and the previous one. Not a GPU cost; it is submission latency,
    /// i.e. how far the host ran ahead of (or behind) the GPU. 0.0 for the
    /// first buffer, which has no predecessor.
    pub gap_ms: f64,
}

/// Coarse GPU-clock totals for one encoder's command buffers. Timestamps are
/// read only after the caller's existing wait; requesting this summary never
/// submits, waits, or creates another command buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuExecutionSummary {
    pub buffers_completed: usize,
    pub buffers_without_timing: usize,
    pub own_ms: f64,
    pub first_start_s: Option<f64>,
    pub last_end_s: Option<f64>,
}

impl GpuExecutionSummary {
    fn include(&mut self, buffer: &CommandBufferRef) {
        if buffer.status() != MTLCommandBufferStatus::Completed {
            self.buffers_without_timing += 1;
            return;
        }
        let start_s = buffer.gpu_start_time();
        let end_s = buffer.gpu_end_time();
        if !(start_s.is_finite() && end_s.is_finite() && start_s > 0.0 && end_s > start_s) {
            self.buffers_without_timing += 1;
            return;
        }
        self.buffers_completed += 1;
        self.own_ms += (end_s - start_s) * 1e3;
        self.first_start_s = Some(
            self.first_start_s
                .map_or(start_s, |value| value.min(start_s)),
        );
        self.last_end_s = Some(self.last_end_s.map_or(end_s, |value| value.max(end_s)));
    }

    pub fn merge(&mut self, other: Self) {
        self.buffers_completed += other.buffers_completed;
        self.buffers_without_timing += other.buffers_without_timing;
        self.own_ms += other.own_ms;
        if let Some(start_s) = other.first_start_s {
            self.first_start_s = Some(
                self.first_start_s
                    .map_or(start_s, |value| value.min(start_s)),
            );
        }
        if let Some(end_s) = other.last_end_s {
            self.last_end_s = Some(self.last_end_s.map_or(end_s, |value| value.max(end_s)));
        }
    }

    pub fn span_ms(self) -> Option<f64> {
        self.last_end_s
            .zip(self.first_start_s)
            .map(|(end, start)| (end - start) * 1e3)
    }

    /// Includes gaps between command buffers; this is not GPU execution time.
    pub fn gap_ms(self) -> Option<f64> {
        self.span_ms().map(|span| (span - self.own_ms).max(0.0))
    }
}

/// Report a non-`Completed` command buffer with the label it carries.
///
/// `KernelError::CommandFailed` is a bare "Metal command buffer failed": it names
/// neither which buffer failed nor when, and every non-completed status collapses
/// into it. A 32k-context prefill that dies after ~273 s produced exactly that one
/// line, which is enough to know *that* something failed and nothing about *what*.
///
/// The status is printed with it, because `-[MTLCommandBuffer status]` *is* bound
/// (`CommandBufferRef::status`) and needs no FFI either. It separates a genuine
/// execution error from the other non-completed cases: on the read-page-fault
/// campaign it reported `status=Error` every time, which is what rules out a
/// stall or an uncommitted buffer and points at the GPU-side fault instead.
///
/// Naming the phase costs nothing and needs no FFI: `-[MTLCommandBuffer label]`
/// *is* bound by metal-rs (`CommandBufferRef::label`), and callers can label the
/// work they encode. `-[MTLCommandBuffer error]` would carry the driver's own
/// `localizedDescription`, but it is unbound in metal-rs 0.33 and reaching it by
/// raw `msg_send` turned a clean `exit 1` into a segfault on the failure path —
/// strictly worse than the bare message, so the labels are the diagnostic.
fn command_failed(buffer: &CommandBuffer) -> KernelError {
    let label = buffer.label();
    let status = buffer.status();
    if label.is_empty() {
        eprintln!("Metal command buffer failed (unlabelled) status={status:?}");
    } else {
        eprintln!("Metal command buffer '{label}' failed status={status:?}");
    }
    KernelError::CommandFailed
}

/// Dispatches per command buffer. MLX uses 50 on this hardware class
/// (`mlx/backend/metal/device.cpp`, arch `'s'` -> `max_ops_per_buffer_ = 50`,
/// alongside a 50 MB cap) and omlx ships 16 for its multi-rank default
/// (`omlx/cluster/deployment.py`). Those are measured values on an M4-class
/// part, not guesses, and they are the direct fix for our symptom: one buffer
/// holding a whole prefill (~8k dispatches) is what made the host spend 58 s
/// wall on work whose GPU time is a few seconds.
///
/// The same value is now also the decode default, via
/// [`decode_max_dispatches_per_buffer`]. Decode needs it for the opposite
/// reason: a step is small enough to encode in ~5 ms, so with the whole step in
/// one uncommitted buffer the GPU receives nothing until the host has finished
/// encoding and then runs ~73 ms with the host blocked in the barrier. Commit
/// every 50 dispatches instead and the two overlap. The one barrier per step is
/// still there — the next token is the argmax of this step's logits — but it no
/// longer has to wait for the encode as well.
pub const MAX_DISPATCHES_PER_BUFFER: u32 = 50;

/// Deferred sparse embedding decode holds rolled buffers until the host stages
/// the selected embedding row. 500 dispatches per buffer ensures a full 31B decode step
/// (~360 dispatches) executes in a single command buffer, avoiding driver allocation
/// stalls from queuing multiple deferred command buffers per step.
pub const DEFERRED_SPARSE_DISPATCHES_PER_BUFFER: u32 = 500;

/// Command buffers allowed in flight. MLX's `MAX_ACTIVE_TASKS = 10`
/// (`mlx/transforms.cpp`); past it the host blocks on a condvar. We measured
/// `new_command_buffer()` blocking ~175 ms once ~64 buffers were outstanding,
/// so staying well under that is deliberate.
pub const MAX_IN_FLIGHT: usize = 8;

/// MEASUREMENT OVERRIDE: `KAPLUMBA_MAX_IN_FLIGHT=N` shrinks the in-flight
/// window, and 1 serialises completely (every rolled command buffer is waited
/// on before the next is encoded).
///
/// This exists because a window of 9 is a *licence to race*: `forward_chunk`
/// writes `scratch.token_ids` and `scratch.query_positions` from the host once
/// per chunk, and with 9 buffers outstanding the GPU may still be hundreds of
/// dispatches into the previous chunk when that happens. Setting this to 1 is
/// how to tell a genuine numerical difference between two chunk sizes apart
/// from the shared-memory race. Not a product setting.
fn max_in_flight() -> usize {
    static CACHE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        std::env::var("KAPLUMBA_MAX_IN_FLIGHT")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|value| (1..=64).contains(value))
            .unwrap_or(MAX_IN_FLIGHT)
    })
}

fn max_dispatches_per_buffer() -> u32 {
    static CACHE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        std::env::var("KAPLUMBA_MAX_DISPATCHES_PER_BUFFER")
            .ok()
            .and_then(|value| value.trim().parse::<u32>().ok())
            .unwrap_or(MAX_DISPATCHES_PER_BUFFER)
    })
}

/// Dispatches per command buffer for a **decode** step. Defaults to
/// [`MAX_DISPATCHES_PER_BUFFER`]; `KAPLUMBA_DECODE_MAX_DISPATCHES_PER_BUFFER=N`
/// overrides it.
///
/// Separate from [`max_dispatches_per_buffer`] on purpose. Prefill already
/// rolls at the default and is correct doing so; the decode path used to call
/// `set_max_dispatches(2500)`, which disabled rolling entirely and left a whole
/// step in one uncommitted buffer. Folding that into the one shared
/// `KAPLUMBA_MAX_DISPATCHES_PER_BUFFER` knob would make the A/B for the decode
/// threshold also move prefill's, which is exactly the confound §3 of the
/// measurement plan warns about. With its own variable, the A and B arms differ
/// in one number and nothing else.
pub fn decode_max_dispatches_per_buffer() -> u32 {
    static CACHE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        std::env::var("KAPLUMBA_DECODE_MAX_DISPATCHES_PER_BUFFER")
            .ok()
            .and_then(|value| value.trim().parse::<u32>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(MAX_DISPATCHES_PER_BUFFER)
    })
}

impl<'q> MetalEncoder<'q> {
    pub fn new(queue: &'q CommandQueue) -> Result<Self, KernelError> {
        let (command_buffer, encoder) = Self::pair(queue);
        Ok(Self {
            command_buffer,
            encoder,
            queue,
            in_flight: Vec::new(),
            deferred: Vec::new(),
            defer_submissions: false,
            deferred_inputs_staged: false,
            dispatches: 0,
            dispatches_total: 0,
            ended: false,
            command_buffers: 1,
            stamped: Vec::new(),
            max_dispatches: max_dispatches_per_buffer(),
            gpu_timing_enabled: false,
            completed_gpu_timing: GpuExecutionSummary::default(),
            internal_wait_ms: 0.0,
        })
    }

    /// Enable timestamp reads for buffers that complete at existing natural
    /// waits. This does not change command-buffer submission or wait behavior.
    pub fn enable_gpu_timing(&mut self) {
        self.gpu_timing_enabled = true;
    }

    /// Return the effective dispatch cap after caller-specific overrides.
    pub fn dispatch_limit_per_buffer(&self) -> u32 {
        self.max_dispatches
    }

    /// Time spent in encoder-owned barriers, measured only when GPU timing was
    /// explicitly enabled for diagnostics.
    pub fn internal_wait_ms(&self) -> f64 {
        self.internal_wait_ms
    }

    /// Summarize completed buffers after the caller's normal `wait`.
    pub fn gpu_execution_summary(&self) -> Option<GpuExecutionSummary> {
        if !self.gpu_timing_enabled {
            return None;
        }
        let mut summary = self.completed_gpu_timing;
        for buffer in &self.in_flight {
            summary.include(buffer);
        }
        Some(summary)
    }

    /// Override the dispatch limit before rolling to a new command buffer.
    pub fn set_max_dispatches(&mut self, max: u32) {
        self.max_dispatches = max;
    }

    /// Hold rolled command buffers unsubmitted until this step is terminally
    /// committed. The caller must stage every shared host input before that
    /// commit. The mode is opt-in and bounded to one decode step.
    pub fn defer_submissions(&mut self) {
        debug_assert!(self.deferred.is_empty() && self.dispatches_total == 0);
        self.defer_submissions = true;
        self.deferred_inputs_staged = false;
    }

    /// Authorize submission after the caller has populated the shared input
    /// buffers referenced by this deferred step.
    pub fn mark_deferred_inputs_staged(&mut self) -> Result<(), KernelError> {
        if !self.defer_submissions {
            return Err(KernelError::InvalidInput(
                "encoder has no deferred step awaiting host input".to_string(),
            ));
        }
        self.deferred_inputs_staged = true;
        Ok(())
    }

    fn ensure_deferred_inputs_staged(&self) -> Result<(), KernelError> {
        if self.defer_submissions
            && !self.deferred_inputs_staged
            && (self.dispatches > 0 || !self.deferred.is_empty())
        {
            return Err(KernelError::InvalidInput(
                "deferred submission before shared input staging".to_string(),
            ));
        }
        Ok(())
    }

    /// A fresh command buffer and the compute encoder on it, both retained.
    ///
    /// Metal's queue/encoder factory methods return autoreleased Objective-C
    /// objects. Retain both handles before draining a local pool so dropping an
    /// abandoned encoder releases its unsubmitted command buffers promptly,
    /// instead of leaving them owned by the caller's outer pool until it exits.
    fn pair(queue: &CommandQueue) -> (CommandBuffer, ComputeCommandEncoder) {
        metal::objc::rc::autoreleasepool(|| {
            let command_buffer: CommandBuffer = queue.new_command_buffer().to_owned();
            let encoder: ComputeCommandEncoder =
                command_buffer.new_compute_command_encoder().to_owned();
            (command_buffer, encoder)
        })
    }

    /// Move to a fresh command buffer and encoder, which re-arms dispatching
    /// after anything that ended the old pair.
    fn rearm(&mut self) {
        let (command_buffer, encoder) = Self::pair(self.queue);
        self.command_buffers += 1;
        self.command_buffer = command_buffer;
        self.encoder = encoder;
        self.dispatches = 0;
        self.ended = false;
    }

    /// `end_encoding` on the current encoder, exactly once.
    ///
    /// Metal raises an Objective-C exception — an abort, not an error return —
    /// both for a second `end_encoding` and for dropping an encoder that was
    /// never ended, so the single choke point here is what keeps either from
    /// being reachable.
    fn end(&mut self) {
        if !self.ended {
            self.encoder.end_encoding();
            self.ended = true;
        }
    }

    /// Encoding into an ended encoder is the same abort, and a silent one in
    /// release builds, so the misuse is caught wherever debug assertions are on.
    fn assert_live(&self) {
        debug_assert!(
            !self.ended,
            "dispatching into a MetalEncoder that has already been ended; \
             commit_terminal is terminal and flush_and_wait/commit_stamped are not, \
             so this is a use-after-terminal",
        );
    }

    /// Command buffers this encoder has created over its lifetime, including
    /// the one it is encoding into right now.
    ///
    /// The rolling scheme in [`Self::tick`] is unconditional: it applies to every
    /// `dispatch_*`, so a decode step that encodes thousands of dispatches
    /// commits them in `MAX_DISPATCHES_PER_BUFFER` slices exactly like a
    /// prefill. This counter is the evidence, and a decode step is expected to
    /// report tens, not one.
    pub fn command_buffers_created(&self) -> usize {
        self.command_buffers
    }

    /// Every compute dispatch encoded over this encoder's lifetime.
    ///
    /// This is the denominator a kernel fusion is measured on. A decode step
    /// issues ~1400 of them, and the non-GEMV ones are small enough that the
    /// inter-dispatch bubble, not the kernel, is a material share of the step:
    /// measured own time for the non-GEMV kernels is 7.45 ms against an
    /// uninstrumented step of ~81.5 ms, so ~5.4 ms of the non-GEMV tax is
    /// launch latency that only fewer dispatches can remove.
    pub fn dispatches_encoded(&self) -> usize {
        self.dispatches_total
    }

    /// Encode a 1D dispatch of `threads` threads into the current command buffer.
    pub fn dispatch_1d(
        &mut self,
        pipeline: &ComputePipelineState,
        bindings: &[Option<&Buffer>],
        params: &[u8],
        threads: u64,
        threads_per_group: u64,
    ) -> Result<(), KernelError> {
        self.assert_live();
        if threads == 0 || threads_per_group == 0 {
            return Err(KernelError::InvalidInput(
                "kernel thread and threadgroup counts must be non-zero".to_string(),
            ));
        }
        self.bind_and_dispatch(
            pipeline,
            bindings,
            params,
            MTLSize::new(threads, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        )
    }

    /// Encode a 2D threadgroup dispatch into the current command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_2d(
        &mut self,
        pipeline: &ComputePipelineState,
        bindings: &[TensorRef<'_>],
        params: &[u8],
        groups_x: u64,
        groups_y: u64,
        threads_per_group_x: u64,
        threads_per_group_y: u64,
    ) -> Result<(), KernelError> {
        self.assert_live();
        if groups_x == 0 || groups_y == 0 || threads_per_group_x == 0 || threads_per_group_y == 0 {
            return Err(KernelError::InvalidInput(
                "dispatch group and threadgroup sizes must be non-zero".to_string(),
            ));
        }
        self.encoder.set_compute_pipeline_state(pipeline);
        for (index, binding) in bindings.iter().enumerate() {
            self.encoder
                .set_buffer(index as u64, Some(&**binding.buffer), binding.offset);
        }
        self.encoder.set_bytes(
            bindings.len() as u64,
            params.len() as u64,
            params.as_ptr() as *const c_void,
        );
        self.encoder.dispatch_thread_groups(
            MTLSize::new(groups_x, groups_y, 1),
            MTLSize::new(threads_per_group_x, threads_per_group_y, 1),
        );
        self.tick()?;
        Ok(())
    }

    /// Encode a 1D dispatch whose bindings may sit at non-zero byte offsets.
    /// Dispatch `groups` threadgroups of `threads_per_group` threads.
    ///
    /// Needed by kernels that reduce across a threadgroup, which cannot use the
    /// 1D form because the thread-to-row mapping is per-group rather than global.
    pub fn dispatch_groups(
        &mut self,
        pipeline: &ComputePipelineState,
        bindings: &[Option<&Buffer>],
        params: &[u8],
        groups: u64,
        threads_per_group: u64,
    ) -> Result<(), KernelError> {
        self.dispatch_groups_params(pipeline, bindings, &[params], groups, threads_per_group)
    }

    /// Threadgroup dispatch with multiple independent constant-buffer slots.
    /// Metal kernels that declare scalar `constant T&` parameters use one slot
    /// per scalar, unlike kernels that declare a packed parameter struct.
    pub fn dispatch_groups_params(
        &mut self,
        pipeline: &ComputePipelineState,
        bindings: &[Option<&Buffer>],
        params: &[&[u8]],
        groups: u64,
        threads_per_group: u64,
    ) -> Result<(), KernelError> {
        self.assert_live();
        if groups == 0 || threads_per_group == 0 || params.is_empty() {
            return Err(KernelError::InvalidInput(
                "kernel group, threadgroup, and parameter counts must be non-zero".to_string(),
            ));
        }
        self.encoder.set_compute_pipeline_state(pipeline);
        for (index, binding) in bindings.iter().enumerate() {
            self.encoder
                .set_buffer(index as u64, binding.map(|value| &**value), 0);
        }
        for (index, param) in params.iter().enumerate() {
            if param.is_empty() {
                return Err(KernelError::InvalidInput(
                    "kernel constant parameter must be non-empty".to_string(),
                ));
            }
            self.encoder.set_bytes(
                (bindings.len() + index) as u64,
                param.len() as u64,
                param.as_ptr() as *const c_void,
            );
        }
        self.encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
        self.tick()?;
        Ok(())
    }

    pub fn dispatch_1d_offset(
        &mut self,
        pipeline: &ComputePipelineState,
        bindings: &[TensorRef<'_>],
        params: &[u8],
        threads: u64,
        threads_per_group: u64,
    ) -> Result<(), KernelError> {
        self.assert_live();
        if threads == 0 || threads_per_group == 0 {
            return Err(KernelError::InvalidInput(
                "kernel thread and threadgroup counts must be non-zero".to_string(),
            ));
        }
        self.encoder.set_compute_pipeline_state(pipeline);
        for (index, binding) in bindings.iter().enumerate() {
            self.encoder
                .set_buffer(index as u64, Some(&**binding.buffer), binding.offset);
        }
        self.encoder.set_bytes(
            bindings.len() as u64,
            params.len() as u64,
            params.as_ptr() as *const c_void,
        );
        self.encoder.dispatch_threads(
            MTLSize::new(threads, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
        self.tick()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_and_dispatch_slots(
        &mut self,
        pipeline: &ComputePipelineState,
        slots: usize,
        params: &[u8],
        grid: MTLSize,
        threadgroup: MTLSize,
    ) -> Result<(), KernelError> {
        self.encoder.set_compute_pipeline_state(pipeline);
        self.encoder.set_bytes(
            slots as u64,
            params.len() as u64,
            params.as_ptr() as *const std::ffi::c_void,
        );
        self.encoder.dispatch_threads(grid, threadgroup);
        Ok(())
    }

    fn bind_and_dispatch(
        &mut self,
        pipeline: &ComputePipelineState,
        bindings: &[Option<&Buffer>],
        params: &[u8],
        threads: MTLSize,
        threads_per_group: MTLSize,
    ) -> Result<(), KernelError> {
        self.assert_live();
        self.encoder.set_compute_pipeline_state(pipeline);
        for (index, binding) in bindings.iter().enumerate() {
            self.encoder
                .set_buffer(index as u64, binding.map(|value| &**value), 0);
        }
        self.encoder.set_bytes(
            bindings.len() as u64,
            params.len() as u64,
            params.as_ptr() as *const c_void,
        );
        self.encoder.dispatch_threads(threads, threads_per_group);
        self.tick()?;
        Ok(())
    }

    /// Count one dispatch and roll to a fresh command buffer once the buffer is
    /// full, bounding how much work any single buffer carries.
    fn tick(&mut self) -> Result<(), KernelError> {
        self.dispatches += 1;
        self.dispatches_total += 1;
        if self.dispatches >= self.max_dispatches {
            self.roll()?;
        }
        Ok(())
    }

    /// Commit the current buffer without waiting and continue on a fresh one,
    /// keeping at most `MAX_IN_FLIGHT` buffers outstanding. When the window is
    /// full the oldest is waited on; by then it has almost always already
    /// finished, so this throttles submission only when the GPU is genuinely
    /// behind. Ordering between buffers is implicit: a single Metal command
    /// queue executes them in commit order.
    fn roll(&mut self) -> Result<(), KernelError> {
        self.end();
        if self.defer_submissions {
            const MAX_DEFERRED_BUFFERS: usize = 32;
            if self.deferred.len() >= MAX_DEFERRED_BUFFERS {
                return Err(KernelError::InvalidInput(format!(
                    "deferred command-buffer limit {MAX_DEFERRED_BUFFERS} exceeded"
                )));
            }
            self.deferred.push(self.command_buffer.clone());
        } else {
            self.command_buffer.commit();
            self.in_flight.push(self.command_buffer.clone());
            if self.in_flight.len() > max_in_flight() {
                let oldest = self.in_flight.remove(0);
                oldest.wait_until_completed();
                if self.gpu_timing_enabled {
                    self.completed_gpu_timing.include(&oldest);
                }
            }
        }
        self.rearm();
        Ok(())
    }

    /// Commit deferred buffers in their original queue order.
    fn submit_deferred(&mut self) {
        for buffer in std::mem::take(&mut self.deferred) {
            buffer.commit();
            self.in_flight.push(buffer);
        }
    }

    /// End the current compute encoder, commit, and wait, without consuming self.
    ///
    /// Lets a caller profile phases of one logical forward pass by splitting it
    /// across several command buffers. `KAPLUMBA_PROFILE_PHASES` uses this.
    ///
    /// The rolling window is part of "this phase": `tick` rolls every
    /// `MAX_DISPATCHES_PER_BUFFER` dispatches, so the work encoded since the
    /// last flush is spread over `in_flight` plus the current buffer. Draining
    /// it explicitly, instead of `clear()`ing it, keeps the barrier honest
    /// rather than resting on the argument that a single Metal queue executes
    /// in commit order — which is what makes waiting on the newest buffer
    /// already imply that every older one finished. That argument does hold
    /// today (every buffer here was committed to `queue`), so the old
    /// `clear()` was not a live miscompile, but it is precisely the invariant a
    /// future multi-queue change would break silently. Draining oldest-first
    /// also applies back-pressure in submission order, and taking the buffers
    /// out of the vector means a panic mid-drain cannot drop the tail.
    pub fn flush_and_wait(&mut self) -> Result<(), KernelError> {
        if self.dispatches == 0 && self.in_flight.is_empty() && self.deferred.is_empty() {
            return Ok(());
        }
        self.ensure_deferred_inputs_staged()?;
        self.end();
        self.submit_deferred();
        self.command_buffer.commit();
        for buffer in std::mem::take(&mut self.in_flight) {
            buffer.wait_until_completed();
        }
        self.command_buffer.wait_until_completed();
        // A compute encoder is single-use, so continue on a fresh buffer. The
        // pair is owned, so dropping the old one is what returns its memory.
        self.rearm();
        Ok(())
    }

    /// Commit and wait for this queue even when this encoder has no work.
    ///
    /// A pipelined caller can submit work through encoder A, then reach a host
    /// read/migration through a fresh encoder B before A has completed. The
    /// ordinary [`Self::flush_and_wait`] is intentionally a no-op for an empty
    /// encoder, so it cannot serve as a cross-encoder barrier. Committing B's
    /// empty command buffer on the same queue and waiting for it retires all
    /// earlier committed work in queue order.
    pub fn flush_and_wait_queue(&mut self) -> Result<(), KernelError> {
        let started = self.gpu_timing_enabled.then(std::time::Instant::now);
        self.ensure_deferred_inputs_staged()?;
        self.end();
        self.submit_deferred();
        self.command_buffer.commit();
        for buffer in std::mem::take(&mut self.in_flight) {
            buffer.wait_until_completed();
            if self.gpu_timing_enabled {
                self.completed_gpu_timing.include(&buffer);
            }
        }
        self.command_buffer.wait_until_completed();
        if self.gpu_timing_enabled {
            self.completed_gpu_timing.include(&self.command_buffer);
            if let Some(started) = started {
                self.internal_wait_ms += started.elapsed().as_secs_f64() * 1e3;
            }
        }
        if self.command_buffer.status() != MTLCommandBufferStatus::Completed {
            return Err(command_failed(&self.command_buffer));
        }
        self.rearm();
        Ok(())
    }

    /// End the encoder and drop the work without committing.
    ///
    /// The automatic path is [`Drop`], which ends any encoder still open, so an
    /// error unwinding out of a caller no longer needs this. It stays because
    /// `model.rs` calls it to end the encoder *before* returning an error, and
    /// because ending at the failure point rather than at the end of the scope
    /// releases the bound resources sooner.
    pub fn abandon(&mut self) {
        self.end();
        self.deferred.clear();
        self.defer_submissions = false;
        self.deferred_inputs_staged = false;
    }

    /// Commit without waiting, so several command buffers can be in flight.
    ///
    /// # This is a terminal operation
    ///
    /// Unlike [`Self::flush_and_wait`] and [`Self::commit_stamped`] it does
    /// *not* start a fresh command buffer, so the value is dead for dispatching
    /// afterwards: the `encoder` field still points at the encoder this call just
    /// ended, and the next `dispatch_*` would encode into it and abort on an
    /// Objective-C exception. The only things still legal on the returned value
    /// are [`Self::wait`] (which takes `&self` and so cannot re-arm) and
    /// dropping it, which thanks to [`Drop`] is now safe rather than a trap.
    ///
    /// Reachability of the misuse: the only caller is the device-pick decode
    /// loop in `generate.rs`, which calls `wait()` on the value and then lets it
    /// go out of scope. `dispatches` is deliberately left stale for the same
    /// reason — a fresh buffer would invite another commit. `debug_assert`s on
    /// every `dispatch_*` and here turn a future caller into a debug-build
    /// failure instead of a release-build abort.
    pub fn commit_terminal(&mut self) -> Result<(), KernelError> {
        debug_assert!(
            !self.ended,
            "commit_terminal is terminal: this encoder has already been ended",
        );
        self.ensure_deferred_inputs_staged()?;
        self.end();
        self.submit_deferred();
        self.command_buffer.commit();
        self.in_flight.push(self.command_buffer.clone());
        self.defer_submissions = false;
        self.deferred_inputs_staged = false;
        Ok(())
    }

    /// Wait for this command buffer without consuming it, so a caller that queued
    /// several can read their results in submission order.
    ///
    /// The `in_flight` loop is redundant — every buffer here was committed to
    /// the one queue in commit order, and a Metal command queue executes in
    /// commit order, so waiting on the newest transitively waits on the older
    /// ones. It is kept explicit anyway: the loop is a handful of pointers and
    /// it makes the barrier independent of that ordering argument surviving a
    /// future change (e.g. spreading work over several queues).
    ///
    /// Takes `&self`, so it cannot drain `stamped`; a buffer parked there by
    /// [`Self::commit_stamped`] is waited on by [`Self::take_gpu_stamps`].
    pub fn wait(&self) {
        self.command_buffer.wait_until_completed();
        for buffer in &self.in_flight {
            buffer.wait_until_completed();
        }
    }

    pub fn commit_and_wait(mut self) -> Result<(), KernelError> {
        self.ensure_deferred_inputs_staged()?;
        self.end();
        self.submit_deferred();
        self.command_buffer.commit();
        self.defer_submissions = false;
        self.deferred_inputs_staged = false;
        self.command_buffer.wait_until_completed();
        // Buffers rolled out mid-forward are committed but unfinished. On one
        // in-order queue the wait above already covers them, but drain them
        // anyway so the barrier does not depend on that.
        //
        // Their status is checked too, not just waited on. A fault in a ROLLED
        // buffer used to be discarded here: only `self.command_buffer` was
        // inspected, so a prefill that rolled (which it does as soon as it
        // exceeds `max_dispatches`) reported success while the GPU had already
        // errored on an earlier buffer. That converts a crash into silently
        // wrong output -- the worst outcome available, and the reason a rolling
        // A/B appeared to "fix" a fault that was never fixed.
        for buffer in std::mem::take(&mut self.in_flight) {
            buffer.wait_until_completed();
            if buffer.status() != MTLCommandBufferStatus::Completed {
                return Err(command_failed(&buffer));
            }
        }
        if self.command_buffer.status() != MTLCommandBufferStatus::Completed {
            return Err(command_failed(&self.command_buffer));
        }
        Ok(())
    }

    /// Commit the work encoded so far under `label` and continue on a fresh
    /// command buffer, without waiting.
    ///
    /// This is [`Self::commit_terminal`] without the terminality -- the encoder
    /// is re-armed -- plus two things: the buffer is labelled, and it is parked
    /// in `stamped` so [`Self::take_gpu_ms`] can
    /// read `GPUStartTime` / `GPUEndTime` off it later. Because the queue
    /// serialises command buffers, the retained buffers form an ordered
    /// timeline even though none of them is waited on here.
    ///
    /// Does not touch `in_flight` and does not apply `MAX_IN_FLIGHT`
    /// back-pressure, so a caller that stamps every phase of every token
    /// without ever calling [`Self::take_gpu_ms`] would grow `stamped` without
    /// bound; drain it periodically (it is also what bounds GPU work in
    /// flight, since nothing here waits).
    pub fn commit_stamped(&mut self, label: &str) -> Result<(), KernelError> {
        self.ensure_deferred_inputs_staged()?;
        self.end();
        self.submit_deferred();
        self.command_buffer.set_label(label);
        self.command_buffer.commit();
        self.stamped
            .push((label.to_string(), self.command_buffer.clone()));
        self.rearm();
        Ok(())
    }

    /// Commit the work encoded so far under `label`, wait for it and for every
    /// rolled buffer, and park it in `stamped` for a GPU measurement.
    ///
    /// This exists because [`Self::commit_and_wait`] takes `self`, and a
    /// measurement needs the buffer *after* it has completed:
    /// `GPUStartTime` / `GPUEndTime` are undefined until then. So the only way
    /// to time a region of work with these two primitives was to commit it
    /// terminal and never look at it -- which is precisely how a decode step
    /// ended up with no GPU-clock measurement at all.
    ///
    /// Unlike [`Self::wait`] it does not touch the fresh buffer that
    /// `commit_stamped` re-armed: that buffer has never been committed, and
    /// waiting on a buffer Metal never enqueued is not a documented operation.
    /// Every buffer it does wait on is status-checked, so a failed dispatch is
    /// still an error rather than a plausible-looking number.
    pub fn commit_stamped_and_wait(&mut self, label: &str) -> Result<(), KernelError> {
        self.commit_stamped(label)?;
        for (_, buffer) in &self.stamped {
            buffer.wait_until_completed();
            if buffer.status() != MTLCommandBufferStatus::Completed {
                return Err(command_failed(buffer));
            }
        }
        for buffer in std::mem::take(&mut self.in_flight) {
            buffer.wait_until_completed();
            if buffer.status() != MTLCommandBufferStatus::Completed {
                return Err(command_failed(&buffer));
            }
        }
        Ok(())
    }

    /// Commit the work encoded since the last commit, wait for it, and leave
    /// the encoder terminal.
    ///
    /// `commit_stamped` re-arms a fresh command buffer. Dropping the encoder
    /// then *releases that buffer without ever committing it*, and a Metal
    /// queue that has accumulated enough uncommitted command buffers blocks in
    /// `new_command_buffer` rather than allocating another -- which is a hang
    /// that looks like nothing at all from the outside. Measured here: a loop
    /// that creates one encoder per "step" and drops it after
    /// `commit_stamped_and_wait` blocks indefinitely in `new_command_buffer`
    /// after a few hundred steps.
    ///
    /// So a caller that makes a command buffer per step has to end the step
    /// with this, not with a drop. The buffer committed here is normally empty,
    /// which costs a few microseconds.
    pub fn finish(&mut self) -> Result<(), KernelError> {
        self.ensure_deferred_inputs_staged()?;
        self.end();
        self.submit_deferred();
        self.command_buffer.commit();
        self.defer_submissions = false;
        self.deferred_inputs_staged = false;
        self.command_buffer.wait_until_completed();
        for buffer in std::mem::take(&mut self.in_flight) {
            buffer.wait_until_completed();
        }
        if self.command_buffer.status() != MTLCommandBufferStatus::Completed {
            return Err(command_failed(&self.command_buffer));
        }
        Ok(())
    }

    /// Wait on every buffer retained by [`Self::commit_stamped`] and return its
    /// GPU measurement, in commit order.
    ///
    /// The timestamp is read only after `wait_until_completed`, which the Metal
    /// docs require: before completion `GPUStartTime` / `GPUEndTime` hold
    /// undefined values rather than zero. Waiting here also makes the returned
    /// timeline a real barrier, so it can be compared against host wall clock.
    ///
    /// This does not touch the current command buffer, so the encoder left open
    /// by the last [`Self::commit_stamped`] is still open afterwards: end it
    /// with a commit or [`Self::abandon`] before dropping `self`, or let
    /// [`Drop`] do it.
    pub fn take_gpu_stamps(&mut self) -> Vec<GpuStamp> {
        let retained = std::mem::take(&mut self.stamped);
        let mut stamps = Vec::with_capacity(retained.len());
        let mut previous_end: Option<f64> = None;
        for (label, buffer) in retained {
            buffer.wait_until_completed();
            let start_s = buffer.gpu_start_time();
            let end_s = buffer.gpu_end_time();
            stamps.push(GpuStamp {
                label,
                start_s,
                end_s,
                own_ms: (end_s - start_s) * 1e3,
                gap_ms: previous_end.map_or(0.0, |previous| (start_s - previous) * 1e3),
            });
            previous_end = Some(end_s);
        }
        stamps
    }

    /// Per-label GPU time in milliseconds, measured on the GPU clock, for the
    /// buffers retained by [`Self::commit_stamped`], in commit order.
    ///
    /// Each value is that buffer's own duration (`GPUEndTime - GPUStartTime`),
    /// which is the number to quote as the cost of that phase. Gaps between
    /// consecutive buffers are submission latency, not GPU work, so they are
    /// deliberately not folded in here; use [`Self::take_gpu_stamps`] when the
    /// gap matters.
    pub fn take_gpu_ms(&mut self) -> Vec<(String, f64)> {
        self.take_gpu_stamps()
            .into_iter()
            .map(|stamp| (stamp.label, stamp.own_ms))
            .collect()
    }
}

impl Drop for MetalEncoder<'_> {
    /// End the encoder if it is still open, so dropping an encoder on an error
    /// path cannot raise.
    ///
    /// Metal traps (`SIGTRAP` in a debug build, an Objective-C exception that
    /// aborts otherwise) when a compute encoder is deallocated without
    /// `endEncoding`. Before this existed, that meant every `?` in a caller that
    /// encoded into a `MetalEncoder` — `generate.rs`'s prefill, for one — was a
    /// process abort on any error, not a returned `Err`, which is why callers had
    /// to hand-place `abandon()` on each path and one missed path was enough.
    /// `ended` is the only thing this consults, and every method that ends the
    /// encoder goes through [`MetalEncoder::end`], so a second `end_encoding`
    /// here is impossible — which matters, because Metal traps on that too.
    fn drop(&mut self) {
        self.end();
    }
}

#[cfg(test)]
mod tests {
    use std::process::{Command, Stdio};
    use std::time::Instant;

    use metal::{CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions};

    use super::*;

    /// Busy enough that a dispatch is measurable on the GPU clock, cheap enough
    /// that a few hundred of them stay inside a test's time budget.
    const BURN_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void burn(device float* out [[buffer(0)]],
                 constant uint& iters [[buffer(1)]],
                 uint gid [[thread_position_in_grid]])
{
    float acc = float(gid);
    for (uint i = 0; i < iters; ++i) {
        acc = fma(acc, 1.0000001f, 0.25f);
    }
    out[gid] = acc;
}
"#;

    const THREADS: u64 = 256 * 256;
    const THREADS_PER_GROUP: u64 = 256;
    const CHEAP_ITERS: u32 = 64;

    /// Compiles [`BURN_SOURCE`] at runtime so these tests need nothing from
    /// `build.rs`. Returns `None` on a machine with no Metal device, which
    /// turns each test below into a no-op instead of a failure.
    fn burn_context() -> Option<(Device, CommandQueue, ComputePipelineState, Buffer)> {
        let device = Device::system_default()?;
        let library = device
            .new_library_with_source(BURN_SOURCE, &CompileOptions::new())
            .ok()?;
        let function = library.get_function("burn", None).ok()?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .ok()?;
        let out = device.new_buffer(THREADS * 4, MTLResourceOptions::StorageModePrivate);
        let queue = device.new_command_queue();
        Some((device, queue, pipeline, out))
    }

    fn burn(
        encoder: &mut MetalEncoder<'_>,
        pipeline: &ComputePipelineState,
        out: &Buffer,
        iters: u32,
    ) {
        encoder
            .dispatch_1d(
                pipeline,
                &[Some(out)],
                &iters.to_ne_bytes(),
                THREADS,
                THREADS_PER_GROUP,
            )
            .expect("dispatch");
    }

    const ABANDON_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void mark(device uint* out [[buffer(0)]],
                 constant uint& marker [[buffer(1)]],
                 uint tid [[thread_position_in_grid]]) {
    if (tid == 0) out[0] = marker;
}
"#;

    /// Reproduce the chat EOS path: encode a sparse-style deferred lookahead,
    /// then abandon it without submitting. Each step creates 21 rolled buffers
    /// like the production 2,100-dispatch / 100-dispatch split.
    fn abandon_deferred_steps(cycles: usize) {
        let Some(device) = Device::system_default() else {
            eprintln!("NO_METAL_DEVICE");
            return;
        };
        let library = device
            .new_library_with_source(ABANDON_SOURCE, &CompileOptions::new())
            .expect("compile abandon marker kernel");
        let function = library.get_function("mark", None).expect("mark function");
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .expect("mark pipeline");
        let sentinel = device.new_buffer(4, MTLResourceOptions::StorageModeShared);
        unsafe { *(sentinel.contents() as *mut u32) = 0 };
        let queue = device.new_command_queue();
        let marker = 0x51A7_u32.to_ne_bytes();

        for cycle in 0..cycles {
            eprintln!("cycle={cycle} phase=encoder-create");
            let mut encoder = MetalEncoder::new(&queue).expect("new deferred encoder");
            encoder.defer_submissions();
            encoder.set_max_dispatches(1);
            for dispatch in 0..21 {
                if dispatch == 20 {
                    eprintln!("cycle={cycle} phase=last-roll-entering");
                }
                encoder
                    .dispatch_1d(&pipeline, &[Some(&sentinel)], &marker, 1, 1)
                    .expect("encode deferred sentinel write");
            }
            assert_eq!(encoder.deferred.len(), 21);
            assert!(
                encoder
                    .deferred
                    .iter()
                    .all(|buffer| buffer.status() == MTLCommandBufferStatus::NotEnqueued)
            );
            encoder.abandon();
            drop(encoder);

            // A later queue barrier would observe any accidental submission.
            let barrier: CommandBuffer =
                metal::objc::rc::autoreleasepool(|| queue.new_command_buffer().to_owned());
            barrier.commit();
            barrier.wait_until_completed();
            let value = unsafe { *(sentinel.contents() as *const u32) };
            assert_eq!(
                value, 0,
                "abandoned EOS lookahead executed at cycle {cycle}"
            );
        }
    }

    /// Regression gate for queue exhaustion described in
    /// `spec/chat-pipeline-hang`. Run it in a child so a regression can be
    /// killed without wedging the test runner.
    #[test]
    fn eos_lookahead_abandon_releases_queue_capacity() {
        const WORKER: &str = "KAPLUMBA_ABANDON_WORKER";
        if std::env::var_os(WORKER).is_some() {
            abandon_deferred_steps(256);
            return;
        }
        if Device::system_default().is_none() {
            return;
        }

        let mut child = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "encoder::tests::eos_lookahead_abandon_releases_queue_capacity",
                "--nocapture",
            ])
            .env(WORKER, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn isolated Metal lifetime worker");
        // Metal library/pipeline setup alone takes >8 seconds on a cold driver.
        // Keep the child timeout bounded, but leave room for initialization before
        // the worker's per-cycle phases are monitored.
        const WORKER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
        let deadline = std::time::Instant::now() + WORKER_TIMEOUT;
        let mut timed_out = false;
        loop {
            if child.try_wait().expect("poll worker").is_some() {
                break;
            }
            if std::time::Instant::now() >= deadline {
                timed_out = true;
                child.kill().expect("kill timed-out worker");
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let output = child.wait_with_output().expect("collect worker output");
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("NO_METAL_DEVICE") {
            return;
        }
        assert!(
            !timed_out,
            "worker exhausted its {WORKER_TIMEOUT:?} deadline; last phase: {}\n{stderr}",
            stderr
                .lines()
                .filter(|line| line.starts_with("cycle=") && line.contains("phase="))
                .last()
                .unwrap_or("no phase marker")
        );
        assert!(
            output.status.success(),
            "worker failed with {:?}:\n{stderr}",
            output.status.code()
        );
    }

    #[test]
    fn flush_and_wait_completes_every_rolled_buffer() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        for _ in 0..(MAX_DISPATCHES_PER_BUFFER as usize + 5) {
            burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        }
        let rolled: Vec<CommandBuffer> = encoder.in_flight.clone();
        assert_eq!(
            rolled.len(),
            1,
            "the 50-dispatch boundary should have rolled exactly one buffer"
        );

        encoder.flush_and_wait().expect("flush");

        assert!(encoder.in_flight.is_empty());
        for buffer in &rolled {
            assert_eq!(
                buffer.status(),
                MTLCommandBufferStatus::Completed,
                "flush_and_wait returned with a rolled buffer still unfinished"
            );
        }
        encoder.abandon();
    }

    #[test]
    fn opt_in_gpu_summary_reads_completed_rolls_without_changing_the_route() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        assert_eq!(encoder.gpu_execution_summary(), None);
        encoder.enable_gpu_timing();
        encoder.defer_submissions();
        encoder.set_max_dispatches(1);
        for _ in 0..9 {
            burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        }
        let expected_buffers = encoder.command_buffers_created();
        assert_eq!(encoder.dispatches_encoded(), 9);
        assert_eq!(encoder.deferred.len(), 9);
        assert!(
            encoder
                .deferred
                .iter()
                .all(|buffer| { buffer.status() == MTLCommandBufferStatus::NotEnqueued })
        );
        encoder.mark_deferred_inputs_staged().expect("stage marker");
        encoder.commit_terminal().expect("terminal commit");
        encoder.wait();

        let summary = encoder
            .gpu_execution_summary()
            .expect("opt-in timing summary");
        assert_eq!(
            summary.buffers_completed + summary.buffers_without_timing,
            expected_buffers,
            "every submitted buffer must be accounted for, including rolls retired by existing back-pressure"
        );
        assert!(summary.buffers_completed > 0);
        assert!(summary.own_ms > 0.0);
        assert!(summary.span_ms().unwrap() >= summary.own_ms);
        assert!(summary.gap_ms().unwrap() >= 0.0);
    }

    #[test]
    fn empty_encoder_queue_barrier_waits_for_prior_encoder_work() {
        let Some((_device, queue, _pipeline, _out)) = burn_context() else {
            return;
        };
        let event = _device.new_shared_event();
        let prior = queue.new_command_buffer();
        prior.encode_wait_for_event(&event, 1);
        prior.commit();

        // B is a fresh encoder with no dispatches. Its ordinary flush is a
        // no-op; the queue barrier must enqueue an empty command buffer after
        // A's event-blocked work and wait until the helper thread signals it.
        let mut barrier = MetalEncoder::new(&queue).expect("barrier encoder");
        let signal_event = event.clone();
        let signal = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(40));
            signal_event.set_signaled_value(1);
        });
        let started = Instant::now();
        barrier
            .flush_and_wait_queue()
            .expect("cross-encoder queue barrier");
        let elapsed = started.elapsed();
        signal.join().expect("event signal thread");

        assert!(
            elapsed >= std::time::Duration::from_millis(30),
            "empty encoder returned before prior queue work was released: {elapsed:?}"
        );
        assert_eq!(prior.status(), MTLCommandBufferStatus::Completed);
        barrier.abandon();
    }

    #[test]
    fn commit_terminal_then_wait_completes_every_buffer() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        for _ in 0..(MAX_DISPATCHES_PER_BUFFER as usize + 5) {
            burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        }
        encoder.commit_terminal().expect("commit");

        encoder.wait();

        for buffer in &encoder.in_flight {
            assert_eq!(buffer.status(), MTLCommandBufferStatus::Completed);
        }
    }

    #[test]
    fn deferred_rolls_stay_unsubmitted_until_terminal_commit() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        encoder.set_max_dispatches(2);
        encoder.defer_submissions();
        for _ in 0..5 {
            burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        }

        assert_eq!(encoder.deferred.len(), 2);
        assert_eq!(
            encoder.deferred[0].status(),
            MTLCommandBufferStatus::NotEnqueued,
            "a rolled buffer was submitted before shared input staging"
        );
        assert_eq!(
            encoder.deferred[1].status(),
            MTLCommandBufferStatus::NotEnqueued,
            "deferred buffers must remain unsubmitted until the step is ready"
        );

        let rolled = encoder.deferred.clone();
        let early = encoder
            .commit_terminal()
            .expect_err("terminal submit must require staged shared input");
        assert!(
            early
                .to_string()
                .contains("deferred submission before shared input staging")
        );
        assert!(
            rolled
                .iter()
                .all(|buffer| buffer.status() == MTLCommandBufferStatus::NotEnqueued)
        );
        encoder
            .mark_deferred_inputs_staged()
            .expect("mark host input ready");
        encoder.commit_terminal().expect("terminal commit");
        encoder.wait();
        for buffer in rolled.iter().chain(encoder.in_flight.iter()) {
            assert_eq!(buffer.status(), MTLCommandBufferStatus::Completed);
        }
        assert!(encoder.deferred.is_empty());
    }

    #[test]
    fn abandoning_deferred_rolls_never_submits_them() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        encoder.set_max_dispatches(1);
        encoder.defer_submissions();
        burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        let rolled = encoder.deferred[0].clone();
        encoder.abandon();
        drop(encoder);

        assert_eq!(
            rolled.status(),
            MTLCommandBufferStatus::NotEnqueued,
            "abandon must discard deferred work without submission"
        );
    }

    #[test]
    fn deferred_roll_count_has_a_hard_limit() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        encoder.set_max_dispatches(1);
        encoder.defer_submissions();
        for _ in 0..32 {
            burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        }
        let error = encoder
            .dispatch_1d(
                &pipeline,
                &[Some(&out)],
                &CHEAP_ITERS.to_ne_bytes(),
                THREADS,
                THREADS_PER_GROUP,
            )
            .expect_err("33rd rolled buffer must exceed the per-step bound");
        assert!(
            error
                .to_string()
                .contains("deferred command-buffer limit 32"),
            "unexpected bound error: {error}"
        );
        encoder.abandon();
    }

    #[test]
    fn deferred_decode_sized_step_fits_below_the_buffer_limit() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        encoder.set_max_dispatches(DEFERRED_SPARSE_DISPATCHES_PER_BUFFER);
        encoder.defer_submissions();
        for _ in 0..2100 {
            burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        }

        assert_eq!(
            encoder.deferred.len(),
            (2100 / DEFERRED_SPARSE_DISPATCHES_PER_BUFFER) as usize
        );
        assert!(encoder.deferred.len() < 32);
        assert!(
            encoder
                .deferred
                .iter()
                .all(|buffer| { buffer.status() == MTLCommandBufferStatus::NotEnqueued })
        );
        encoder
            .mark_deferred_inputs_staged()
            .expect("stage deferred inputs");
        encoder.commit_terminal().expect("submit decode-sized step");
        encoder.wait();
    }

    #[test]
    fn empty_queue_barrier_preserves_deferred_mode_for_cache_growth() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        encoder.set_max_dispatches(1);
        encoder.defer_submissions();
        encoder
            .flush_and_wait_queue()
            .expect("empty cache-growth barrier");
        assert!(encoder.defer_submissions);

        burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        assert_eq!(encoder.deferred.len(), 1);
        assert_eq!(
            encoder.deferred[0].status(),
            MTLCommandBufferStatus::NotEnqueued
        );
        encoder.abandon();
    }

    /// The rolling scheme is not a prefill-only optimisation: every `dispatch_*`
    /// ticks, so a decode-sized step lands in tens of small command buffers
    /// rather than one giant one. This is the check that `tick` keeps applying
    /// after the per-call scheme was added.
    #[test]
    fn a_decode_sized_step_rolls_rather_than_using_one_buffer() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        // A decode-sized step of a 31B-class model at 1 query. The constant is
        // only a scale choice for this rolling test; the real figure is
        // 1617 dispatches/token, measured via `MetalEncoder::dispatches_total`
        // under `KAPLUMBA_COUNT_BUFFERS=1`.
        //
        // (This comment has been corrected twice and was circular both times:
        // it first claimed "measured: 42 command buffers per step", which is
        // exactly 2100/50 -- this constant divided by the default budget. It
        // was then corrected to "`forward_buffer_into_step` calls
        // `set_max_dispatches(2500)`, so it never rolls", which was true of
        // the callers, not of `tick`: the mechanism works, the threshold was
        // simply set above the step size. The callers now ask for
        // `decode_max_dispatches_per_buffer()`, 50 by default, and the step
        // rolls again.)
        const DECODE_DISPATCHES: usize = 2100;
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        for _ in 0..DECODE_DISPATCHES {
            burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        }

        let expected = 1 + DECODE_DISPATCHES / MAX_DISPATCHES_PER_BUFFER as usize;
        assert_eq!(
            encoder.command_buffers_created(),
            expected,
            "a decode-sized step should roll every {MAX_DISPATCHES_PER_BUFFER} dispatches, \
             not encode into a single command buffer",
        );
        assert_eq!(
            encoder.dispatches,
            (DECODE_DISPATCHES % MAX_DISPATCHES_PER_BUFFER as usize) as u32,
            "the trailing partial slice is the only work left in the current buffer",
        );
        encoder.commit_and_wait().expect("wait");
    }

    /// Dropping without ending used to be a Metal trap, which is why callers had
    /// to place `abandon()` on every error path. This is the regression check:
    /// if `Drop` stops ending the encoder, this test aborts the process instead
    /// of failing.
    #[test]
    fn dropping_an_unfinished_encoder_does_not_trap() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        drop(encoder);

        // Same again with nothing encoded at all: an encoder created and dropped
        // is the cheapest way to hit a missing `endEncoding`.
        let encoder = MetalEncoder::new(&queue).expect("encoder");
        drop(encoder);
    }

    /// `commit_terminal` leaves nothing dispatchable, and ending must not
    /// double-fire: the flag it leaves behind is what keeps `Drop` from calling
    /// `endEncoding` a second time, and a double `endEncoding` traps.
    #[test]
    fn terminal_commit_leaves_the_encoder_ended() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        encoder.commit_terminal().expect("commit");
        assert!(
            encoder.ended,
            "commit_terminal must leave the encoder ended"
        );
        // Dropping here is the double-end check: without the flag it would trap.
        drop(encoder);
    }

    #[test]
    fn commit_stamped_keeps_working_after_the_first_stamp() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        encoder.commit_stamped("first").expect("stamp");
        assert_eq!(encoder.dispatches, 0);
        // Encoding into the ended encoder of the stamped buffer would raise an
        // Objective-C exception and abort, so getting here at all is the check.
        burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        encoder.commit_stamped("second").expect("stamp");
        let stamps = encoder.take_gpu_stamps();
        assert_eq!(
            stamps.iter().map(|s| s.label.as_str()).collect::<Vec<_>>(),
            ["first", "second"]
        );
        // The buffer `commit_stamped` left open is still usable, and ending it
        // with nothing encoded is legal.
        encoder.commit_and_wait().expect("wait");
    }

    #[test]
    fn gpu_timestamps_are_plausible_and_scale_with_work() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        let started = Instant::now();
        burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        encoder.commit_stamped("cheap").expect("stamp");
        for _ in 0..8 {
            burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        }
        encoder.commit_stamped("heavy").expect("stamp");
        let stamps = encoder.take_gpu_stamps();
        let host_ms = started.elapsed().as_secs_f64() * 1e3;

        assert_eq!(
            stamps.iter().map(|s| s.label.as_str()).collect::<Vec<_>>(),
            ["cheap", "heavy"]
        );
        for stamp in &stamps {
            assert!(
                stamp.start_s > 0.0 && stamp.end_s > 0.0,
                "gpu timestamps read as zero/garbage: {stamp:?}"
            );
            assert!(
                stamp.own_ms > 0.0 && stamp.own_ms < 60_000.0,
                "gpu duration out of range: {stamp:?}"
            );
        }
        // One queue executes in commit order, so the two intervals cannot overlap.
        assert!(
            stamps[0].end_s <= stamps[1].start_s,
            "stamped buffers overlapped on the GPU timeline: {stamps:?}"
        );
        assert!(
            stamps[1].own_ms > stamps[0].own_ms,
            "eight dispatches measured no more GPU time than one: {stamps:?}"
        );
        assert_eq!(stamps[0].gap_ms, 0.0);
        let gpu_total_ms: f64 = stamps.iter().map(|stamp| stamp.own_ms).sum();
        // The GPU was serialised and the host blocked on it, so GPU time is
        // bounded by the host time of the same region, and within an order of
        // magnitude of it: a disagreement here is the bug this feature exists
        // to catch.
        assert!(
            gpu_total_ms <= host_ms + 1.0,
            "GPU time {gpu_total_ms} ms exceeds host time {host_ms} ms"
        );
        assert!(
            host_ms - gpu_total_ms < 5_000.0,
            "host spent {host_ms} ms while the GPU spent {gpu_total_ms} ms"
        );
        assert!(encoder.take_gpu_stamps().is_empty());
        encoder.abandon();
    }

    #[test]
    fn take_gpu_ms_returns_own_duration_in_commit_order() {
        let Some((_device, queue, pipeline, out)) = burn_context() else {
            return;
        };
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        encoder.commit_stamped("a").expect("stamp");
        burn(&mut encoder, &pipeline, &out, CHEAP_ITERS);
        encoder.commit_stamped("b").expect("stamp");

        let measured = encoder.take_gpu_ms();

        assert_eq!(
            measured
                .iter()
                .map(|(label, _)| label.as_str())
                .collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert!(
            measured.iter().all(|(_, ms)| *ms > 0.0),
            "expected non-zero GPU time per label: {measured:?}"
        );
        assert!(encoder.take_gpu_ms().is_empty(), "take_gpu_ms must drain");
        encoder.abandon();
    }
}
