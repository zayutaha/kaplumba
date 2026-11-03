#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'fileutils'
require File.expand_path("measure_pure_decode", __dir__)

# T3 Baseline Measurement Runner
EVIDENCE_DIR = File.expand_path('../evidence', __dir__)
FileUtils.mkdir_p(EVIDENCE_DIR)

PROMPTS = {
  short: "Write a clear, comprehensive essay on the history and architecture of Unix operating systems.",
  context_4k: ("In software engineering, modularity and abstraction are foundational concepts. " * 70) + "\n\nAnalyze how these principles apply to modern microkernel design.",
  context_8k: ("Explain the principles of compiler optimization, instruction scheduling, and register allocation. " * 110) + "\n\nSynthesize these techniques for Apple Silicon unified memory architectures."
}

SEEDS = [42, 1337, 2026]
RUNS_COUNT = 3

puts "=== Running T3 Live Pure-Decode Baseline Matrix ==="
all_results = []

PROMPTS.each do |context_label, prompt_text|
  puts "\n--- Workload Context: #{context_label.to_s.upcase} ---"
  
  RUNS_COUNT.times do |run_idx|
    seed = SEEDS[run_idx]
    puts "  [Run #{run_idx + 1}/#{RUNS_COUNT}] Context: #{context_label}, Seed: #{seed}, Tokens: 128..."
    measurer = PureDecodeMeasurer.new(
      port: 18765,
      prompt: prompt_text,
      max_tokens: 128,
      seed: seed,
      temperature: 0.7,
      top_p: 0.8,
      top_k: 20
    )

    res = measurer.execute_run
    res[:context_label] = context_label
    res[:run_index] = run_idx + 1
    all_results << res

    w0 = res[:windows].first || {}
    puts sprintf("    Speed: %5.2f tg/s | Decode Time: %6.3f s | TTFT: %7.1f ms | Cache: %5.2f%% (%d/%d) | Swap: +%.1f MB",
                 w0[:tgs] || 0.0, res[:overall_decode_sec], res[:ttft_ms],
                 res[:cache_hit_rate], res[:compute_ready_hits], res[:expert_demands],
                 res[:swap_growth_mb])
  end
end

receipt_path = File.join(EVIDENCE_DIR, 't3-baseline-runs.json')
File.write(receipt_path, JSON.pretty_generate(all_results))
puts "\nBaseline matrix complete. Raw receipts saved to #{receipt_path}."
