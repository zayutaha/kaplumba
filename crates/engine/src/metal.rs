use metal::{Buffer, CommandQueue, Device, MTLResourceOptions};
use thiserror::Error;

pub const DEFAULT_RESIDENT_LIMIT_BYTES: u64 = 18_000_000_000;

/// The resident-weight ceiling, overridable with `KAPLUMBA_RESIDENT_LIMIT`.
///
/// This exists because the ceiling is a *policy* number -- how much of a 24 GiB
/// box the loader is willing to fill -- and testing a policy needs to move it.
/// The 4 bpw / 8 bpw-head checkpoint needs 18,046,374,518 bytes resident, which is
/// 46 MB over the default, and there is no other way to ask "does the failure go
/// away when the whole model is in the arena" without editing a constant and
/// rebuilding.
///
/// Read once, at first use, and the override is rejected rather than clamped: a
/// typo'd value that silently becomes the default is worse than a load that
/// refuses to start.
pub fn resident_limit_bytes() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| match std::env::var("KAPLUMBA_RESIDENT_LIMIT") {
        Ok(raw) => match raw.trim().parse::<u64>() {
            Ok(value) if value >= 1_000_000_000 => value,
            Ok(value) => panic!(
                "KAPLUMBA_RESIDENT_LIMIT is {value} bytes, which is below the 1 GB floor; \
                 a value that small cannot hold a model and is almost certainly a unit \
                 mistake (did you mean MB or GB?)"
            ),
            Err(_) => panic!("KAPLUMBA_RESIDENT_LIMIT is {raw:?}, which is not a byte count"),
        },
        Err(_) => DEFAULT_RESIDENT_LIMIT_BYTES,
    })
}
pub const DEFAULT_SEGMENT_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum MetalError {
    #[error("Metal system device is unavailable")]
    DeviceUnavailable,
    #[error("invalid Metal buffer size {0}")]
    InvalidBufferSize(u64),
    #[error("Metal buffer allocation returned {actual} bytes for requested {requested}")]
    AllocationSizeMismatch { requested: u64, actual: u64 },
    #[error("Metal shared buffer has no accessible contents")]
    ContentsUnavailable,
    #[error("Metal residency set error: {0}")]
    ResidencySetUnavailable(String),
}

pub struct MetalContext {
    device: Device,
    queue: CommandQueue,
    max_buffer_length: u64,
}

impl MetalContext {
    pub fn new() -> Result<Self, MetalError> {
        let device = Device::system_default().ok_or(MetalError::DeviceUnavailable)?;
        let queue = device.new_command_queue();
        let max_buffer_length = device.max_buffer_length();
        if max_buffer_length == 0 {
            return Err(MetalError::InvalidBufferSize(0));
        }
        Ok(Self {
            device,
            queue,
            max_buffer_length,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn queue(&self) -> &CommandQueue {
        &self.queue
    }

    pub fn max_buffer_length(&self) -> u64 {
        self.max_buffer_length
    }

    pub fn allocate_shared(&self, length: u64) -> Result<Buffer, MetalError> {
        if length == 0 || length > self.max_buffer_length {
            return Err(MetalError::InvalidBufferSize(length));
        }
        let buffer = self
            .device
            .new_buffer(length, MTLResourceOptions::StorageModeShared);
        let actual = buffer.length();
        if actual != length {
            return Err(MetalError::AllocationSizeMismatch {
                requested: length,
                actual,
            });
        }
        Ok(buffer)
    }
}

pub fn shared_contents(buffer: &Buffer) -> Result<*mut std::ffi::c_void, MetalError> {
    let contents = buffer.contents();
    if contents.is_null() {
        Err(MetalError::ContentsUnavailable)
    } else {
        Ok(contents)
    }
}

use metal::foreign_types::ForeignType;
use objc::runtime::Object;
use objc::{msg_send, sel, sel_impl};

/// Standing Metal 3 residency set holding weight buffers resident on the GPU
/// without triggering POSIX `mlock` (avoiding wired-memory exhaustion in macOS).
pub struct ResidencySet {
    raw: *mut Object,
    /// How many allocations were added -- the probe hook that lets
    /// `probe_shared_weights_footprint` assert R4 (arena segments *and*
    /// zero-copy views registered) without poking at Objective-C state.
    allocations: std::sync::atomic::AtomicUsize,
}

unsafe impl Send for ResidencySet {}
unsafe impl Sync for ResidencySet {}

impl ResidencySet {
    pub fn new(device: &Device, initial_capacity: usize) -> Result<Self, MetalError> {
        unsafe {
            let class = objc::runtime::Class::get("MTLResidencySetDescriptor");
            let Some(class) = class else {
                return Err(MetalError::ResidencySetUnavailable(
                    "MTLResidencySetDescriptor class unavailable".to_string(),
                ));
            };
            let desc: *mut Object = msg_send![class, new];
            if desc.is_null() {
                return Err(MetalError::ResidencySetUnavailable(
                    "failed to allocate MTLResidencySetDescriptor".to_string(),
                ));
            }
            if initial_capacity > 0 {
                let () = msg_send![desc, setInitialCapacity: initial_capacity];
            }
            let mut error: *mut Object = std::ptr::null_mut();
            let device_ptr = device.as_ptr() as *mut Object;
            let set: *mut Object =
                msg_send![device_ptr, newResidencySetWithDescriptor:desc error:&mut error];
            let () = msg_send![desc, release];
            if set.is_null() {
                return Err(MetalError::ResidencySetUnavailable(
                    "device failed to create MTLResidencySet".to_string(),
                ));
            }
            Ok(Self {
                raw: set,
                allocations: std::sync::atomic::AtomicUsize::new(0),
            })
        }
    }

    pub fn add_allocation(&self, buffer: &Buffer) {
        if !self.raw.is_null() {
            unsafe {
                let buf_ptr = buffer.as_ptr() as *mut Object;
                let () = msg_send![self.raw, addAllocation: buf_ptr];
            }
            self.allocations
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Number of buffers registered via [`Self::add_allocation`].
    pub fn allocation_count(&self) -> usize {
        self.allocations.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn commit(&self) {
        if !self.raw.is_null() {
            unsafe {
                let () = msg_send![self.raw, commit];
            }
        }
    }

    pub fn request_residency(&self) {
        if !self.raw.is_null() {
            unsafe {
                let () = msg_send![self.raw, requestResidency];
            }
        }
    }
}

impl Drop for ResidencySet {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let () = msg_send![self.raw, release];
            }
        }
    }
}

/// Owns the queue registration and the residency set as one lifetime unit.
/// The queue retains the set, so the set must not also retain the queue.
pub struct ResidencyRegistration {
    set: ResidencySet,
    queue: Option<CommandQueue>,
}

impl ResidencyRegistration {
    pub fn attach(set: ResidencySet, queue: CommandQueue) -> Result<Self, MetalError> {
        if set.raw.is_null() {
            return Err(MetalError::ResidencySetUnavailable(
                "cannot attach an unavailable residency set".to_string(),
            ));
        }
        unsafe {
            let q_ptr = queue.as_ptr() as *mut Object;
            let () = msg_send![q_ptr, addResidencySet: set.raw];
        }
        Ok(Self {
            set,
            queue: Some(queue),
        })
    }

    pub fn allocation_count(&self) -> usize {
        self.set.allocation_count()
    }

    pub fn is_attached_to_queue(&self, queue: &CommandQueue) -> bool {
        self.queue
            .as_ref()
            .is_some_and(|attached| attached.as_ptr() == queue.as_ptr())
    }

    pub fn detach(&mut self) {
        if let Some(queue) = self.queue.take() {
            unsafe {
                let q_ptr = queue.as_ptr() as *mut Object;
                let () = msg_send![q_ptr, removeResidencySet: self.set.raw];
            }
        }
    }
}

impl Drop for ResidencyRegistration {
    fn drop(&mut self) {
        self.detach();
    }
}
