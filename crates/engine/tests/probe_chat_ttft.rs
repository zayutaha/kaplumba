//! Unit probe and structural invariant verification for sub-300ms TTFT in `--chat`.
//!
//! Validates:
//! 1. Immediate Token 1 streaming: Token 1 must be emitted to `on_text` before
//!    entering the pipelined decode loop and before any decode step wait.
//! 2. `ttft_ms` timing: Recorded after the first visible output callback returns
//!    and stored in `TurnStats`.

use kaplumba_engine::chat::TurnStats;

#[test]
fn test_turn_stats_ttft_fields() {
    let stats = TurnStats {
        prefill_tokens: 18,
        generated_tokens: 25,
        decode_tok_s: 15.8,
        ttft_ms: 142.5,
    };
    assert_eq!(stats.prefill_tokens, 18);
    assert_eq!(stats.generated_tokens, 25);
    assert_eq!(stats.decode_tok_s, 15.8);
    assert_eq!(stats.ttft_ms, 142.5);
    assert!(stats.ttft_ms > 0.0);
}

#[test]
fn test_token_1_streamed_before_decode_loop() {
    let src = std::fs::read_to_string(format!("{}/src/chat.rs", env!("CARGO_MANIFEST_DIR")))
        .expect("failed to read crates/engine/src/chat.rs");

    let pipelined = src
        .split("if pipelined {")
        .nth(1)
        .and_then(|body| body.split("// Fallback: barrier per token").next())
        .expect("pipelined decode section");

    let (before_loop, in_loop) = pipelined
        .split_once("loop {")
        .expect("pipelined must contain loop {");

    // 1. Prefill completes before loop
    assert!(
        before_loop.contains("let mut token = if self.greedy"),
        "prefill token argmax/sampling must happen before loop"
    );

    // 2. Active Token 1 streaming before loop
    let has_active_token1_streaming = before_loop.lines().any(|line| {
        let trimmed = line.trim();
        !trimmed.starts_with("//")
            && !trimmed.starts_with("/*")
            && !trimmed.starts_with('*')
            && trimmed.contains("emit_and_record_ttft(")
    });
    assert!(
        has_active_token1_streaming,
        "token 1 must have an active emit_and_record_ttft call BEFORE loop begins! \
         Emitting inside or after the loop introduces a full decode step delay to TTFT."
    );

    // 3. Pipelined loop waits on previous step
    assert!(
        in_loop.contains("wait_and_measure_decode(&previous"),
        "loop must contain previous.wait() for step pipelining"
    );
}

#[test]
fn test_ttft_measured_after_first_visible_output() {
    let src = std::fs::read_to_string(format!("{}/src/chat.rs", env!("CARGO_MANIFEST_DIR")))
        .expect("failed to read crates/engine/src/chat.rs");

    let turn_fn = src
        .split("pub fn turn_controlled<F, C>")
        .nth(1)
        .and_then(|body| body.split("    fn finish_turn(").next())
        .expect("controlled turn function");

    let turn_start = turn_fn
        .find("let turn_started = std::time::Instant::now();")
        .expect("turn_started timestamp recorded at start of turn");
    let restore = turn_fn
        .find("self.restore_prefix()?")
        .expect("invalid cache must restore before prefill");

    let prefill = turn_fn
        .find("forward_chat_prefill_into_vec(&ids, &positions, &mut logits)")
        .expect("prefill forward execution");

    let first_visible = turn_fn
        .find("emit_and_record_ttft(")
        .expect("first visible output must go through the TTFT recorder");

    assert!(
        turn_start < restore && restore < prefill,
        "TTFT must include cache restoration and precede prefill"
    );

    assert!(
        prefill < first_visible,
        "TTFT must be finalized only after the first visible output"
    );

    let recorder = src
        .split("fn emit_and_record_ttft<F>")
        .nth(1)
        .and_then(|body| body.split("#[derive(Debug, Error)]").next())
        .expect("TTFT recorder helper");
    let callback = recorder
        .find("let result = on_text(text);")
        .expect("output callback must run");
    let recorded = recorder
        .find("*ttft_ms = turn_started.elapsed()")
        .expect("TTFT must be recorded");
    assert!(
        callback < recorded,
        "TTFT must include the first visible output callback"
    );
}

#[test]
fn test_ttft_phase_profile_is_opt_in_and_records_required_phases() {
    let src = std::fs::read_to_string(format!("{}/src/chat.rs", env!("CARGO_MANIFEST_DIR")))
        .expect("failed to read crates/engine/src/chat.rs");
    let profile = src
        .split("impl TtftTrace {")
        .nth(1)
        .and_then(|body| body.split("fn emit_and_record_ttft").next())
        .expect("TTFT trace implementation");
    assert!(profile.contains("KAPLUMBA_CHAT_TTFT_PROFILE"));
    assert!(profile.contains("== Some(std::ffi::OsStr::new(\"1\"))"));
    for phase in [
        "restore={:.2}ms",
        "setup={:.2}ms",
        "prefill={:.2}ms",
        "first_select={:.2}ms",
        "detokenize={:.2}ms",
        "selection_to_visible={:.2}ms",
        "callback_flush={:.2}ms",
        "total={:.2}ms",
    ] {
        assert!(profile.contains(phase), "missing profile phase {phase}");
    }
    assert!(src.contains("selection_started.elapsed().as_secs_f64()"));
    assert!(
        src.matches("ttft_trace.record_detokenization(").count() >= 6,
        "every token push/final flush must contribute to detokenization timing"
    );
    assert!(
        profile.contains("if self.enabled && !self.reported"),
        "profiling output must be gated and emitted at most once per turn"
    );
}
