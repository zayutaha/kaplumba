#!/usr/bin/env ruby
# frozen_string_literal: true

# One 128-output screen against one live server process: start the server with
# the cache-split profile, send one request, capture /status before and after,
# and print the decode rate and the allocation the growth produced.
#
# Usage: ruby screen.rb OUT_DIR [PORT]
#
# The server is the repository's Python front end; it launches the native
# binary under test. Only one model process may run at a time.

require 'fileutils'
require 'json'
require 'net/http'
require 'socket'

ROOT = '/private/tmp/splash-read-ahead-42-47'
PYTHON = '/private/tmp/splash-t3b1-worktree/.venv/bin/python'
BINARY = ENV.fetch('SPLASH_BINARY', '/private/tmp/splash-read-ahead-42-build/splash')
MODEL_DIR = '/Users/zayaantaha/Library/Application Support/Splash/models/.selections/' \
            '67b829a2f5d4acfe96c1a0de207fee7f56b1906c5ddd3c9ea6105e585c9808d3'
MODEL_ID = 'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S'
PROMPT_DEFAULT = 'Write a comprehensive field guide for a systems engineer designing a reliable, ' \
         'high-performance single-user AI inference server. Cover model loading, memory ' \
         'budgeting, file-backed expert weights, speculative decoding, exact token ' \
         'verification, SSD read scheduling, concurrency, observability, failure recovery, ' \
         'and performance testing. Use 12 numbered sections. For every section, explain the ' \
         'key design choices, give a concrete example, and list at least three failure modes ' \
         'with mitigations. Write at least 1,500 words, continue through every section, and ' \
         'do not end with a short summary.'
PROMPT = ENV.fetch('PROMPT1', PROMPT_DEFAULT)

out_dir = File.expand_path(ARGV.fetch(0))
port = Integer(ARGV.fetch(1, '18790'))
FileUtils.mkdir_p(out_dir)
raise 'output directory is not empty' unless Dir.empty?(out_dir)
File.write(File.join(out_dir, 'swap-before-launch.txt'), `sysctl -n vm.swapusage`.strip + "\n")

env = {
  'PYTHONPATH' => ROOT,
  'SPLASH_FORCE_LOAD' => '1',
  'SPLASH_DECODE_MODE' => 'dflash',
  'SPLASH_EXPERT_EXECUTION' => 'overlap',
  'SPLASH_EXPERT_CACHE_POLICY' => 'arc',
  'SPLASH_EXPERT_READ_AHEAD' => 'bounded:1',
  'SPLASH_EXPERT_PREFETCH_LIMIT' => '1',
  'SPLASH_AHEAD_READERS' => '8',
  'SPLASH_WEIGHT_NOCACHE' => '1',
  'SPLASH_MOE_TILE' => 'staged',
  'SPLASH_EXPERT_STAGING_LANES' => ENV.fetch('STAGING_LANES', '1')
}
%w[SPLASH_TOKEN_TRACE SPLASH_MOE_RESIDENT_ERROR_TRACE SPLASH_MOE_RESIDENT_ERROR_BLOCKS
   SPLASH_EXPERT_DECODE_HOST_STEP_GPU].each do |key|
  env[key] = ENV[key] if ENV.key?(key)
end
# The per-layout slot table is optional; unset keeps the engine's own
# block-weighted plan (the baseline). Values are totals in geometry order and
# a single-block layout needs all 512 of its experts.
env['SPLASH_EXPERT_SLOTS_BY_LAYOUT'] = ENV['TABLE'] if ENV['TABLE'] && !ENV['TABLE'].empty?

args = [PYTHON, '-m', 'server.server', MODEL_DIR,
        '--model', MODEL_ID, '--port', port.to_s, '--binary', BINARY,
        '--expert-memory', '9200M', '--ple-memory', '25165824',
        '--max-context', '8192', '--kv-format', 'int8',
        '--state-format', 'fp32', '--verify-rows', ENV.fetch('VERIFY_ROWS_PROFILE', 'auto')]
log = File.join(out_dir, 'server.log')
pid = Process.spawn(env, *args, chdir: ROOT, out: log, err: log, pgroup: true)

def status(port)
  Net::HTTP.start('127.0.0.1', port, read_timeout: 5) do |http|
    body = http.get('/status').body
    JSON.parse(body)
  end
end

def wait_ready(port, timeout, pid)
  deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + timeout
  loop do
    raise 'server exited before becoming ready' if Process.waitpid(pid, Process::WNOHANG)
    begin
      body = status(port)
      return body if body['ready']
    rescue StandardError
      nil
    end
    raise 'timed out waiting for ready' if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
    sleep 1
  end
end

def swap
  `sysctl -n vm.swapusage`.strip
end

begin
  wait_ready(port, 180, pid)
  File.write(File.join(out_dir, 'status-before.json'), JSON.generate(status(port)))
  File.write(File.join(out_dir, 'swap-before.txt'), swap + "\n")

  request = {
    'model' => MODEL_ID,
    'messages' => [{ 'role' => 'user', 'content' => PROMPT }],
    'max_tokens' => 128, 'seed' => 42, 'temperature' => 0, 'top_p' => 1.0,
    'stream' => true, 'stream_options' => { 'include_usage' => true },
    'reasoning_effort' => 'none'
  }
  File.write(File.join(out_dir, 'request.json'), JSON.generate(request) + "\n")

  requests = Integer(ENV.fetch('REQUESTS', '1'))
  results = []
  http = Net::HTTP.new('127.0.0.1', port)
  http.read_timeout = 1800
  requests.times do |index|
    request["messages"][0]["content"] = ENV.fetch("PROMPT2") if index == 1
    request["max_tokens"] = Integer(ENV.fetch("OUTPUT_TOKENS", "256"))
    File.write(File.join(out_dir, "request-#{index + 1}.json"), JSON.generate(request) + "\n")
    before = status(port)
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    post = Net::HTTP::Post.new('/v1/chat/completions', 'Content-Type' => 'application/json')
    post.body = JSON.generate(request)
    http.request(post) do |response|
      File.open(File.join(out_dir, "response-#{index + 1}.sse"), 'wb') do |f|
        response.read_body { |chunk| f.write(chunk) }
      end
    end
    elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
    after = status(port)
    File.write(File.join(out_dir, "status-after-#{index + 1}.json"), JSON.generate(after))
    File.write(File.join(out_dir, "elapsed-#{index + 1}.txt"), format("%.3f\n", elapsed))

    metrics = after['metrics'] || {}
    experts = after['streamed_experts'] || {}
    tiers = after.dig('expert_cache_status', 'cache_tiers') || {}
    governor = after['memory_governor'] || {}
    memory = after['memory_actual'] || {}
    # Per-request deltas, so the second request's warm-cache rate is not
    # diluted by the first's cold misses.
    recent = experts['decode'] || {}
    prior = (before['streamed_experts'] || {})['decode'] || {}
    results << {
      'request' => index + 1,
      'elapsed_s' => elapsed.round(3),
      'decode_tokens_per_second' => metrics['decode_tokens_per_second'],
      'decode_wall_ms' => metrics['decode_wall_ms'],
      'gpu_ms' => after.dig('model_timing', 'decode', 'total_gpu_ms'),
      'arena_bytes' => experts['arena_bytes'],
      'staging_bytes' => experts['staging_bytes'],
      'slots' => experts['slots'],
      'l1_slots' => tiers['l1_slots'], 'l2_slots' => tiers['l2_slots'],
      'l2_hits' => tiers['l2_hits'], 'l2_bytes' => tiers['l2_bytes'],
      'demand_read_bytes' => recent['demand_read_bytes'].to_i - prior['demand_read_bytes'].to_i,
      'read_experts' => recent['read'].to_i - prior['read'].to_i,
      'loads' => recent['loads'].to_i - prior['loads'].to_i,
      'host_work_ms' => recent.dig('host_steps', 'work_ms', 'total').to_f -
                        prior.dig('host_steps', 'work_ms', 'total').to_f,
      'governor_limit_bytes' => governor['limit_bytes'],
      'governor_charged_bytes' => governor['charged_bytes'],
      'governor_headroom_bytes' => governor['headroom_bytes'],
      'backend_allocated_bytes' => memory['allocated_bytes'],
      'ple_cache_bytes' => after.dig('streamed_table', 'cache_bytes'),
      'failure' => experts['failure']
    }
    File.write(File.join(out_dir, 'status-after.json'), JSON.generate(after))
  end
  File.write(File.join(out_dir, 'swap-after.txt'), swap + "\n")
  puts JSON.pretty_generate('requests' => results)
ensure
  begin
    Process.kill('-TERM', pid)
  rescue StandardError
    nil
  end
  begin
    Process.wait(pid)
  rescue StandardError
    nil
  end
end
