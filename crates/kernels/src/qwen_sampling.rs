use metal::{Buffer, CompileOptions, ComputePipelineState, Device, Library};

use crate::exl3::KernelError;

const SOURCE: &str = include_str!("qwen_sampling.metal");
const SAMPLE_GROUP_THREADS: u64 = 256;

pub struct QwenSamplingKernels {
    device: Device,
    _library: Library,
    topk_presence_pipeline: ComputePipelineState,
    presence_update_pipeline: ComputePipelineState,
    presence_clear_pipeline: ComputePipelineState,
}

impl QwenSamplingKernels {
    /// Construct only when the Qwen backend is selected. Gemma's shared element
    /// kernel setup does not compile or initialize these Qwen-specific pipelines.
    pub fn new() -> Result<Self, KernelError> {
        let device = Device::system_default().ok_or(KernelError::DeviceUnavailable)?;
        let library = device
            .new_library_with_source(SOURCE, &CompileOptions::new())
            .map_err(KernelError::Shader)?;
        let topk_presence_pipeline =
            crate::pipeline_audit::build(&device, &library, "qwen_sample_topk_presence")?;
        let presence_update_pipeline =
            crate::pipeline_audit::build(&device, &library, "qwen_sample_presence_update")?;
        let presence_clear_pipeline =
            crate::pipeline_audit::build(&device, &library, "qwen_sample_presence_clear")?;
        Ok(Self {
            device,
            _library: library,
            topk_presence_pipeline,
            presence_update_pipeline,
            presence_clear_pipeline,
        })
    }

    /// Apply reply-local presence subtraction, then repetition penalty, and
    /// emit the per-block top-k candidates used by the shared device draw path.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_topk_presence(
        &self,
        encoder: &mut crate::encoder::MetalEncoder,
        logits: &Buffer,
        candidates: &Buffer,
        repetition_membership: &Buffer,
        presence_membership: &Buffer,
        vocab: usize,
        top_k: usize,
        repetition_penalty: f32,
        presence_penalty: f32,
    ) -> Result<(), KernelError> {
        if !repetition_penalty.is_finite() || !(1.0..=2.0).contains(&repetition_penalty) {
            return Err(KernelError::InvalidInput(
                "Qwen repetition penalty must be in [1, 2]".to_string(),
            ));
        }
        if !presence_penalty.is_finite() {
            return Err(KernelError::InvalidInput(
                "Qwen presence penalty must be finite".to_string(),
            ));
        }
        let (count, k_padded, blocks, per_block) =
            crate::elements::ElementKernels::sample_geometry(vocab, top_k)?;
        require_buffer(logits, vocab.checked_mul(2), "Qwen sampler logits")?;
        let bitmap_bytes = presence_bitmap_bytes(vocab)?;
        require_buffer(
            repetition_membership,
            Some(bitmap_bytes),
            "repetition bitmap",
        )?;
        require_buffer(presence_membership, Some(bitmap_bytes), "presence bitmap")?;
        let candidate_bytes = (blocks as usize)
            .checked_mul(k_padded as usize)
            .and_then(|items| items.checked_mul(std::mem::size_of::<u64>()))
            .ok_or_else(|| KernelError::InvalidInput("sampler candidate size overflow".into()))?;
        require_buffer(candidates, Some(candidate_bytes), "sampler candidates")?;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Params {
            count: u32,
            k_padded: u32,
            blocks: u32,
            per_block: u32,
            repetition_penalty: f32,
            presence_penalty: f32,
        }
        let params = Params {
            count,
            k_padded,
            blocks,
            per_block,
            repetition_penalty,
            presence_penalty,
        };
        encoder.dispatch_groups(
            &self.topk_presence_pipeline,
            &[
                Some(logits),
                Some(candidates),
                Some(repetition_membership),
                Some(presence_membership),
            ],
            bytes_of(&params),
            blocks as u64,
            SAMPLE_GROUP_THREADS,
        )
    }

    /// Add the sampled token to generated-reply membership on the GPU.
    pub fn encode_presence_update(
        &self,
        encoder: &mut crate::encoder::MetalEncoder,
        token: &Buffer,
        presence_membership: &Buffer,
        vocab: usize,
    ) -> Result<(), KernelError> {
        require_buffer(token, Some(std::mem::size_of::<u32>()), "sampled token")?;
        require_buffer(
            presence_membership,
            Some(presence_bitmap_bytes(vocab)?),
            "presence bitmap",
        )?;
        let vocab = u32::try_from(vocab).map_err(|_| {
            KernelError::InvalidInput("Qwen vocabulary exceeds u32 address space".to_string())
        })?;
        encoder.dispatch_groups(
            &self.presence_update_pipeline,
            &[Some(token), Some(presence_membership)],
            &vocab.to_le_bytes(),
            1,
            1,
        )
    }

    /// Clear reply-local presence at the start of each assistant response.
    pub fn encode_presence_clear(
        &self,
        encoder: &mut crate::encoder::MetalEncoder,
        presence_membership: &Buffer,
        vocab: usize,
    ) -> Result<(), KernelError> {
        let bytes = presence_bitmap_bytes(vocab)?;
        let words = u32::try_from(vocab.div_ceil(32)).map_err(|_| {
            KernelError::InvalidInput("Qwen presence bitmap exceeds u32 address space".to_string())
        })?;
        require_buffer(presence_membership, Some(bytes), "presence bitmap")?;
        encoder.dispatch_groups(
            &self.presence_clear_pipeline,
            &[Some(presence_membership)],
            &words.to_le_bytes(),
            (words as usize).div_ceil(256) as u64,
            256,
        )
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

fn bytes_of<T>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((value as *const T).cast(), std::mem::size_of::<T>()) }
}

fn presence_bitmap_bytes(vocab: usize) -> Result<usize, KernelError> {
    if vocab == 0 {
        return Err(KernelError::InvalidInput(
            "Qwen vocabulary must be non-zero".to_string(),
        ));
    }
    vocab
        .div_ceil(32)
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| KernelError::InvalidInput("presence bitmap size overflow".to_string()))
}

fn require_buffer(buffer: &Buffer, bytes: Option<usize>, label: &str) -> Result<(), KernelError> {
    let bytes = bytes.ok_or_else(|| KernelError::InvalidInput(format!("{label} size overflow")))?;
    if buffer.length() < bytes as u64 {
        return Err(KernelError::InvalidInput(format!(
            "{label} buffer has {} bytes, needs {bytes}",
            buffer.length()
        )));
    }
    Ok(())
}
