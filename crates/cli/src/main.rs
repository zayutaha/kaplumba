mod args;
mod chat;
mod paste;
mod report;
#[cfg(feature = "web")]
mod serve;

use std::env;
use std::io::IsTerminal;
use std::process::ExitCode;
use std::time::Instant;

use args::{CliArgs, help_text};
use kaplumba_engine::config::{load_config, load_generation_config, load_quantization_config};
use kaplumba_engine::generate::{GenerationConfig, generate, generate_gpu, run_benchmark};
use kaplumba_engine::metrics::{BenchmarkPlan, fixed_benchmark_prompt, measure_rss};
use kaplumba_engine::model::TextModel;
use kaplumba_engine::sampler::SamplerConfig;
use kaplumba_engine::tokenizer::GemmaTokenizer;

/// Pick the measured small-tile K4 prefill route only for interactive CLI chat.
/// This runs before model construction and before the kernel's first-read
/// environment switch is observed. Explicit baseline/candidate switches have
/// priority over the default route.
fn configure_chat_prefill_variant(chat: bool) {
    if !chat || env::var_os("KAPLUMBA_K4_SMALL_PREFILL").is_some() {
        return;
    }
    // SAFETY: called during single-threaded CLI startup, before model loading
    // creates worker threads or any kernel reads this process-wide switch.
    unsafe { env::set_var("KAPLUMBA_K4_32X64_4SG", "1") };
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            // The engine already explained itself on stderr when it declined;
            // repeating the whole thing here is noise. One line, then the code.
            if kaplumba_engine::gpu_lock::is_busy_message(&message) {
                eprintln!("kaplumba: GPU busy, nothing was run. Try again later.");
            } else {
                eprintln!("{message}");
            }
            // "GPU is busy" is not a failure of this run, it is a scheduling
            // outcome, and an agent needs to tell them apart to retry instead of
            // debugging. EX_TEMPFAIL (75) is the conventional code for that.
            if kaplumba_engine::gpu_lock::is_busy_message(&message) {
                ExitCode::from(kaplumba_engine::gpu_lock::EXIT_BUSY as u8)
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

fn run() -> Result<(), String> {
    let arguments = env::args();
    let Some(arguments) = CliArgs::parse(arguments).map_err(|error| error.to_string())? else {
        print!("{}", help_text());
        return Ok(());
    };
    let mut arguments = arguments;

    if arguments.serve {
        #[cfg(feature = "web")]
        {
            return serve::run(
                &arguments.model_path,
                arguments.port,
                arguments.splash_url.as_deref(),
            );
        }
        #[cfg(not(feature = "web"))]
        {
            return Err("this binary was built without the web feature".into());
        }
    }

    // Bare `kaplumba --model DIR` on an interactive terminal used to block in
    // `read_prompt`, which reads stdin to EOF when no `--prompt`/`--prompt-file`
    // was given. The process sat there waiting for Ctrl-D with no output at all,
    // which is indistinguishable from a 12 GB load that had wedged. Chat is what
    // that invocation means to anyone who types it, so that is what it now does.
    //
    // A *piped* stdin is left alone: `echo q | kaplumba --model DIR` is a
    // legitimate one-shot use, and requiring `--prompt` for it would be a
    // regression. This branch is specifically the interactive-terminal case.
    if !arguments.benchmark
        && !arguments.chat
        && arguments.prompt.is_none()
        && arguments.prompt_file.is_none()
        && std::io::stdin().is_terminal()
    {
        arguments.chat = true;
    }
    configure_chat_prefill_variant(arguments.chat);

    let prompt = if arguments.benchmark || arguments.chat {
        String::new()
    } else {
        arguments.read_prompt().map_err(|error| error.to_string())?
    };
    // The load reads 11-16 GB and takes 6-10 s. Previously that was entirely
    // silent, which is the other half of why a healthy load looked like a hang.
    let quantization =
        load_quantization_config(&arguments.model_path.join("quantization_config.json"))
            .map_err(|error| error.to_string())?;
    let model_config = load_config(&arguments.model_path.join("config.json"))
        .map_err(|error| error.to_string())?;
    let context_limit = kaplumba_engine::generate::model_context_limit(
        quantization.bits,
        model_config.max_position_embeddings,
    );
    let model_name = arguments
        .model_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("local model");
    eprintln!("preparing {} ...", quantization.display_label(model_name));
    let load_started = Instant::now();
    // Interactive chat is an explicit request to load, so it bypasses the
    // admission estimate by default. At 32k this may cause system swap.
    let mut model = TextModel::load_from_dir_with_force_load(&arguments.model_path, arguments.chat)
        .map_err(|error| error.to_string())?;
    let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;
    eprintln!("loaded in {load_ms:.0} ms");
    if let Some(census) = model.weight_placement_census() {
        eprintln!(
            "weight placement: checkpoint={} B text={} B vision={} B vision_tensors={} vision_shared_pages={} vision_shared_page_bytes={} B mapped_embedding={} B mapped_hot_pages={} B mapped_cold_pages={} B mapped_hot_cold_overlap={} B mapped_tensor_pages={} B mapped_file={} B copied_payload={} B arena={} B pinned={} B (unique={} B) registered_unique={} B residency={} B alignment_copies={} B",
            census.checkpoint_bytes,
            census.selected_text_bytes,
            census.vision_bytes,
            census.vision_tensor_count,
            census.vision_shared_page_count,
            census.vision_bytes_on_shared_pages,
            census.mapped_embedding_bytes,
            census.mapped_hot_page_bytes,
            census.mapped_cold_page_bytes,
            census.mapped_hot_cold_overlap_bytes,
            census.mapped_tensor_page_bytes,
            census.mapped_file_bytes,
            census.copied_payload_bytes,
            census.arena_bytes,
            census.pinned_bytes,
            census.pinned_unique_bytes,
            census.registered_unique_bytes,
            census.residency_bytes,
            census.alignment_copy_bytes,
        );
    }
    let tokenizer =
        GemmaTokenizer::from_model_dir(&arguments.model_path).map_err(|error| error.to_string())?;
    if arguments.chat {
        return chat::run(&arguments, &mut model, &tokenizer, load_ms, context_limit);
    }
    if arguments.benchmark {
        let prompt_ids =
            fixed_benchmark_prompt(&tokenizer, 2048).map_err(|error| error.to_string())?;
        let result = run_benchmark(
            &mut model,
            &prompt_ids,
            BenchmarkPlan {
                prompt_tokens: prompt_ids.len(),
                warmup_steps: 8,
                measured_tokens: 128,
            },
        )
        .map_err(|error| error.to_string())?;
        println!(
            "benchmark prefill_tok_s={:.3} decode_tok_s={:.3} measured_tokens={} warmup_steps={} peak_resident_pages_bytes={} load_ms={:.3}",
            result.prefill_tokens_per_second,
            result.decode_tokens_per_second,
            result.measured_tokens,
            result.warmup_steps,
            result.peak_resident_pages_bytes,
            load_ms
        );
        return Ok(());
    }
    let checkpoint_generation =
        load_generation_config(&arguments.model_path.join("generation_config.json"))
            .map_err(|error| error.to_string())?;
    let generation_config = GenerationConfig {
        max_new_tokens: arguments.max_new_tokens,
        eos_ids: checkpoint_generation.eos_token_ids,
        sampler: SamplerConfig {
            temperature: arguments.temperature,
            top_k: arguments.top_k,
            top_p: arguments.top_p,
        },
        seed: arguments.seed_or_random(),
        context_limit,
        ..GenerationConfig::default()
    };
    let stream = |chunk: &str| {
        print!("{chunk}");
        use std::io::Write;
        std::io::stdout().flush().map_err(|error| error.to_string())
    };
    let result = if arguments.legacy_path {
        generate(&mut model, &tokenizer, &prompt, &generation_config, stream)
    } else {
        generate_gpu(&mut model, &tokenizer, &prompt, &generation_config, stream)
    }
    .map_err(|error| error.to_string())?;
    println!();
    if arguments.show_ids {
        println!("token_ids: {}", report::format_diagnostic_ids(&result));
    }
    if arguments.show_metrics {
        let metrics = report::RunMetrics {
            load_ms,
            ttft_ms: result.ttft_ms,
            prefill_tokens_per_second: result.prefill_tokens_per_second,
            decode_tokens_per_second: result.decode_tokens_per_second,
            peak_resident_pages_bytes: measure_rss().unwrap_or(0),
        };
        println!("{}", report::format_metrics(&result, metrics));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn small_k4_prefill_is_chat_only_and_respects_baseline_override() {
        let _lock = ENV_LOCK.lock().expect("environment test lock");
        let original_candidate = std::env::var_os("KAPLUMBA_K4_32X64_4SG");
        let original_short_candidate = std::env::var_os("KAPLUMBA_K4_16X64_8SG");
        let original_baseline = std::env::var_os("KAPLUMBA_K4_SMALL_PREFILL");
        unsafe {
            std::env::remove_var("KAPLUMBA_K4_32X64_4SG");
            std::env::remove_var("KAPLUMBA_K4_16X64_8SG");
            std::env::remove_var("KAPLUMBA_K4_SMALL_PREFILL");
        }

        super::configure_chat_prefill_variant(false);
        assert!(std::env::var_os("KAPLUMBA_K4_32X64_4SG").is_none());

        super::configure_chat_prefill_variant(true);
        assert_eq!(
            std::env::var_os("KAPLUMBA_K4_32X64_4SG"),
            Some(OsString::from("1"))
        );

        unsafe {
            std::env::remove_var("KAPLUMBA_K4_32X64_4SG");
            std::env::set_var("KAPLUMBA_K4_SMALL_PREFILL", "1");
        }
        super::configure_chat_prefill_variant(true);
        assert!(std::env::var_os("KAPLUMBA_K4_32X64_4SG").is_none());
        assert_eq!(
            std::env::var_os("KAPLUMBA_K4_SMALL_PREFILL"),
            Some(OsString::from("1"))
        );

        unsafe {
            std::env::remove_var("KAPLUMBA_K4_SMALL_PREFILL");
            std::env::remove_var("KAPLUMBA_K4_32X64_4SG");
            std::env::set_var("KAPLUMBA_K4_16X64_8SG", "1");
        }
        super::configure_chat_prefill_variant(true);
        assert_eq!(
            std::env::var_os("KAPLUMBA_K4_16X64_8SG"),
            Some(OsString::from("1"))
        );
        assert_eq!(
            std::env::var_os("KAPLUMBA_K4_32X64_4SG"),
            Some(OsString::from("1")),
            "candidate rows above 16 must retain the chat fallback"
        );

        unsafe {
            if let Some(value) = original_candidate {
                std::env::set_var("KAPLUMBA_K4_32X64_4SG", value);
            } else {
                std::env::remove_var("KAPLUMBA_K4_32X64_4SG");
            }
            if let Some(value) = original_short_candidate {
                std::env::set_var("KAPLUMBA_K4_16X64_8SG", value);
            } else {
                std::env::remove_var("KAPLUMBA_K4_16X64_8SG");
            }
            if let Some(value) = original_baseline {
                std::env::set_var("KAPLUMBA_K4_SMALL_PREFILL", value);
            } else {
                std::env::remove_var("KAPLUMBA_K4_SMALL_PREFILL");
            }
        }
    }
}
