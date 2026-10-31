#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'net/http'
require 'optparse'
require 'time'
require 'uri'

# T2 Reproducible Measurement Harness for Splash Pure-Decode Research
# Enforces exact 128-token window accounting, timestamp recording, and system telemetry.

class PureDecodeMeasurer
  TARGET_MODEL = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS"

  attr_reader :port, :prompt, :max_tokens, :seed, :temperature, :top_p, :top_k

  def initialize(options = {})
    @port = options[:port] || 18765
    @prompt = options[:prompt] || "Explain the principles of general relativity and space-time curvature in technical detail."
    @max_tokens = options[:max_tokens] || 128
    @seed = options[:seed] || 42
    @temperature = options[:temperature] || 0.7
    @top_p = options[:top_p] || 0.8
    @top_k = options[:top_k] || 20
    @uri = URI("http://127.0.0.1:#{@port}")
  end

  def get_status
    Net::HTTP.start(@uri.host, @uri.port, open_timeout: 2, read_timeout: 5) do |http|
      res = http.get('/status')
      raise "Failed to get /status (code #{res.code})" unless res.code == '200'
      JSON.parse(res.body)
    end
  end

  def get_swap_used_mb
    out = `sysctl -n vm.swapusage 2>/dev/null`.strip
    # total = 2048.00M  used = 623.06M  free = 1424.94M
    if out =~ /used\s*=\s*([\d\.]+)M/
      Regexp.last_match(1).to_f
    else
      0.0
    end
  end

  def execute_run
    swap_before = get_swap_used_mb
    status_before = get_status

    body = {
      "model" => TARGET_MODEL,
      "messages" => [{ "role" => "user", "content" => @prompt }],
      "max_tokens" => @max_tokens,
      "temperature" => @temperature,
      "top_p" => @top_p,
      "top_k" => @top_k,
      "seed" => @seed,
      "stream" => true
    }

    req = Net::HTTP::Post.new('/v1/chat/completions')
    req['Content-Type'] = 'application/json'
    req.body = JSON.generate(body)

    token_timestamps = []
    generated_tokens = []
    t_request_start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    first_token_mono = nil

    Net::HTTP.start(@uri.host, @uri.port, read_timeout: 300) do |http|
      http.request(req) do |response|
        raise "Inference request failed: HTTP #{response.code}" unless response.code == '200'
        response.read_body do |chunk|
          chunk.each_line do |line|
            line = line.strip
            next unless line.start_with?("data: ")
            data = line.sub(/^data:\s*/, "")
            break if data == "[DONE]"
            begin
              parsed = JSON.parse(data)
              delta = parsed.dig("choices", 0, "delta")
              next unless delta
              text = delta["content"] || delta["reasoning_content"]
              if text && !text.empty?
                mono = Process.clock_gettime(Process::CLOCK_MONOTONIC)
                first_token_mono ||= mono
                token_timestamps << mono
                generated_tokens << text
              end
            rescue JSON::ParserError
            end
          end
        end
      end
    end

    t_request_end = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    status_after = get_status
    swap_after = get_swap_used_mb

    total_tokens = generated_tokens.size
    ttft_ms = first_token_mono ? (first_token_mono - t_request_start) * 1000.0 : 0.0

    # Window analysis (strictly 128-token non-overlapping windows)
    windows = []
    total_tokens.times.each_slice(128).with_index do |indices, w_idx|
      w_tokens = indices.size
      w_start_mono = token_timestamps[indices.first]
      w_end_mono = token_timestamps[indices.last]
      w_duration_sec = w_end_mono - w_start_mono
      w_tgs = w_duration_sec > 0 ? (w_tokens / w_duration_sec).round(2) : 0.0
      is_full = (w_tokens == 128)
      is_pass = is_full && (w_tgs >= 30.0)

      windows << {
        window_index: w_idx,
        tokens: w_tokens,
        full_window: is_full,
        duration_sec: w_duration_sec.round(4),
        tgs: w_tgs,
        pass_30tps: is_pass
      }
    end

    # Cache Telemetry
    exp_before = status_before.dig("streamed_experts", "decode") || {}
    exp_after = status_after.dig("streamed_experts", "decode") || {}
    routed_delta = (exp_after["routed"] || 0) - (exp_before["routed"] || 0)
    hits_delta = (exp_after["compute_ready_hits"] || 0) - (exp_before["compute_ready_hits"] || 0)
    hit_rate = routed_delta > 0 ? (hits_delta.to_f / routed_delta * 100.0).round(2) : 100.0

    overall_decode_time = first_token_mono ? (t_request_end - first_token_mono) : 0.0
    overall_tgs = overall_decode_time > 0 ? (total_tokens / overall_decode_time).round(2) : 0.0

    {
      target_model: TARGET_MODEL,
      seed: @seed,
      temperature: @temperature,
      top_p: @top_p,
      top_k: @top_k,
      total_tokens: total_tokens,
      ttft_ms: ttft_ms.round(2),
      overall_decode_sec: overall_decode_time.round(4),
      overall_tgs: overall_tgs,
      expert_demands: routed_delta,
      compute_ready_hits: hits_delta,
      cache_hit_rate: hit_rate,
      swap_before_mb: swap_before,
      swap_after_mb: swap_after,
      swap_growth_mb: (swap_after - swap_before).round(2),
      windows: windows,
      all_windows_pass_30tps: windows.all? { |w| w[:pass_30tps] }
    }
  end
end

if __FILE__ == $PROGRAM_NAME
  options = {}
  OptionParser.new do |opts|
    opts.banner = "Usage: measure_pure_decode.rb [options]"
    opts.on("--port PORT", Integer, "Splash port (default: 18765)") { |v| options[:port] = v }
    opts.on("--prompt TEXT", "User prompt") { |v| options[:prompt] = v }
    opts.on("--tokens N", Integer, "Max tokens (default: 128)") { |v| options[:max_tokens] = v }
    opts.on("--seed N", Integer, "RNG seed (default: 42)") { |v| options[:seed] = v }
    opts.on("--json", "Output raw JSON result") { options[:json] = true }
  end.parse!

  measurer = PureDecodeMeasurer.new(options)
  results = measurer.execute_run

  if options[:json]
    puts JSON.pretty_generate(results)
  else
    puts "\n=== Pure-Decode Measurement Receipt ==="
    puts "Model:                 #{results[:target_model]}"
    puts "Seed / Sampling:       Seed #{results[:seed]} | T=#{results[:temperature]} | top_p=#{results[:top_p]} | top_k=#{results[:top_k]}"
    puts "Tokens Generated:      #{results[:total_tokens]}"
    puts "TTFT:                  #{results[:ttft_ms]} ms"
    puts "Overall Decode Time:   #{results[:overall_decode_sec]} s"
    puts "Overall Speed:         #{results[:overall_tgs]} tg/s"
    puts "Expert Cache Hits:     #{results[:compute_ready_hits]} / #{results[:expert_demands]} (#{results[:cache_hit_rate]}%)"
    puts "Swap Used / Growth:    #{results[:swap_after_mb]} MB (growth: #{results[:swap_growth_mb]} MB)"
    puts "\nPer-Window Breakdown (128-token windows):"
    puts sprintf("%-8s | %-8s | %-12s | %-10s | %-8s", "Window", "Tokens", "Duration (s)", "tg/s", "Status")
    puts "-" * 55
    results[:windows].each do |w|
      status = w[:pass_30tps] ? "PASS (>=30)" : "FAIL (<30)"
      puts sprintf("W%-7d | %-8d | %10.4f s  | %6.2f     | %s",
                   w[:window_index], w[:tokens], w[:duration_sec], w[:tgs], status)
    end
    puts ""
  end
end
