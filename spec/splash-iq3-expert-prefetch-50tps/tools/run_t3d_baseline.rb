#!/usr/bin/env ruby
# frozen_string_literal: true

require 'fileutils'
require 'json'

ROOT = File.expand_path('..', __dir__)
PROMPTS_DIR = File.join(ROOT, 'evidence/prompts')
RECEIPTS_DIR = File.join(ROOT, 'evidence/t3d-receipts')
RAW_DIR = File.join(ROOT, 'evidence/t3d-raw')
CAMPAIGN_PATH = File.join(ROOT, 'evidence/t3d-baseline-campaign.jsonl')
CAPTURE_BIN = File.join(ROOT, 'tools/iq3_chat_capture.rb')

FileUtils.mkdir_p(RECEIPTS_DIR)
FileUtils.mkdir_p(RAW_DIR)

MODEL = 'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S'
URL = 'http://127.0.0.1:18765/v1/chat/completions'

WORKLOADS = [
  { id: 'short', prompt_file: File.join(PROMPTS_DIR, 'workload-1-short.txt'), max_tokens: 128 },
  { id: 'medium', prompt_file: File.join(PROMPTS_DIR, 'workload-2-medium.txt'), max_tokens: 128 },
  { id: 'long', prompt_file: File.join(PROMPTS_DIR, 'workload-3-long.txt'), max_tokens: 128 }
]

MODES = %w[greedy sampled]
STORAGE_MODES = [
  { label: 'uninstrumented', device: 'none' },
  { label: 'instrumented', device: 'disk0' }
]

puts "=== Starting T3d Baseline Execution Matrix ==="

WORKLOADS.each do |workload|
  puts "\n--- Workload: #{workload[:id]} ---"
  MODES.each do |mode|
    STORAGE_MODES.each do |storage|
      replicate_id = "t3d-#{workload[:id]}-#{mode}-#{storage[:label]}"
      raw_path = File.join(RAW_DIR, "#{replicate_id}.raw")
      receipt_path = File.join(RECEIPTS_DIR, "#{replicate_id}.json")

      if File.exist?(receipt_path)
        puts "  Skipping #{replicate_id} (already completed)"
        next
      end

      # Clean old run if exists
      FileUtils.rm_f(raw_path)

      cmd = [
        'ruby', CAPTURE_BIN,
        '--url', URL,
        '--model', MODEL,
        '--prompt-file', workload[:prompt_file],
        '--workload', workload[:id],
        '--mode', mode,
        '--replicate', replicate_id,
        '--arm', 'baseline',
        '--max-tokens', workload[:max_tokens].to_s,
        '--seed', '42',
        '--storage-device', storage[:device],
        '--raw', raw_path,
        '--receipt', receipt_path,
        '--campaign', CAMPAIGN_PATH
      ]

      print "  Running #{replicate_id}... "
      $stdout.flush
      system(*cmd)
      if $?.success? && File.exist?(receipt_path)
        data = JSON.parse(File.read(receipt_path))
        gen_ns = data['first_to_last_generated_output_ns']
        tokens = data['usage']['completion_tokens']
        tok_s = gen_ns && gen_ns > 0 ? (tokens.to_f / (gen_ns / 1e9)) : 0.0
        ttft_ms = (data['request_to_first_generated_output_ns'] || 0) / 1e6
        puts format("SUCCESS | tokens: %d | ttft: %.1f ms | decode: %.2f tok/s", tokens, ttft_ms, tok_s)
      else
        puts "FAILED (exit #{$?.exitstatus})"
      end
    end
  end
end

puts "\n=== T3d Baseline Execution Matrix Complete ==="
