#!/usr/bin/env ruby
# frozen_string_literal: true

require 'fileutils'
require 'json'
require 'net/http'
require 'openssl'
require 'optparse'
require 'socket'
require 'uri'

# Capture exact request-local decode counters by polling Splash's native
# /status endpoint. Start this before submitting one request. It never reads
# SSE and never interpolates missed token boundaries.
module IQ3StatusCapture
  SAMPLE_TOKENS = 128

  class CaptureError < StandardError; end

  module_function

  def capture(url:, output:, interval_ms: 2, timeout_seconds: 3600,
              http_get: nil, monotonic_ns: nil, sleeper: nil)
    rows = []
    uri = URI.parse(url)
    unless %w[http https].include?(uri.scheme) && uri.host && !uri.host.empty?
      raise CaptureError, 'url must be an absolute http(s) URL'
    end
    raise CaptureError, 'url must target the native /status endpoint' unless uri.path == '/status'
    raise CaptureError, 'output path is required' if output.nil? || output.empty?
    expanded_output = File.expand_path(output)
    raise CaptureError, "output already exists: #{expanded_output}" if File.exist?(expanded_output)
    unless interval_ms.is_a?(Numeric) && interval_ms.finite? && interval_ms.positive?
      raise CaptureError, 'interval_ms must be positive and finite'
    end
    unless timeout_seconds.is_a?(Numeric) && timeout_seconds.finite? && timeout_seconds.positive?
      raise CaptureError, 'timeout_seconds must be positive and finite'
    end

    http_get ||= method(:get_status)
    monotonic_ns ||= method(:clock_ns)
    sleeper ||= method(:sleep_seconds)
    deadline = monotonic_ns.call + (timeout_seconds * 1_000_000_000).to_i
    idle_baseline = nil
    target_id = nil
    request_base = nil
    last_global_tokens = nil
    last_global_wall = nil
    last_completed = nil
    last_observed_tokens = nil
    last_observed_wall = nil
    last_logged_tokens = nil
    last_active_generated = nil

    loop do
      raise CaptureError, 'timed out waiting for a complete request' if monotonic_ns.call >= deadline

      body = http_get.call(uri)
      sampled_at = monotonic_ns.call
      status = parse_status(body)
      counters = extract_counters(status)
      active = status.fetch('active_requests')
      completed = counters[:completed]

      if last_global_tokens && counters[:tokens] < last_global_tokens
        raise CaptureError, 'native decode_output_tokens counter reset'
      end
      if last_global_wall && counters[:wall_ms] < last_global_wall
        raise CaptureError, 'native decode_wall_ms counter reset'
      end
      if last_completed && completed < last_completed
        raise CaptureError, 'native requests.completed counter reset'
      end
      last_completed = completed

      if target_id.nil?
        if active.empty?
          if idle_baseline && completed != idle_baseline[:completed]
            raise CaptureError, 'a request completed between polls before its active state was observed'
          end
          idle_baseline = {
            tokens: counters[:tokens], wall_ms: counters[:wall_ms],
            completed: completed, sampled_at: sampled_at
          }
          last_global_tokens = counters[:tokens]
          last_global_wall = counters[:wall_ms]
          sleeper.call(interval_ms / 1000.0)
          next
        end

        raise CaptureError, 'expected one active request; concurrent requests are not supported' unless active.length == 1
        raise CaptureError, 'collector must observe an idle /status sample before the request starts' unless idle_baseline
        request = active.first
        request_id = request['id']
        raise CaptureError, 'active request id must be a positive integer' unless request_id.is_a?(Integer) && request_id.positive?
        raise CaptureError, 'another request completed before this request was identified' unless completed == idle_baseline[:completed]

        target_id = request_id
        request_base = idle_baseline
        last_observed_tokens = 0
        last_observed_wall = 0.0
        last_logged_tokens = 0
        rows << row_for(target_id, 0, 0.0, idle_baseline[:sampled_at])
        last_observed_tokens, last_observed_wall, last_logged_tokens =
          record_progress!(rows, target_id, counters, request_base, sampled_at,
                           last_observed_tokens, last_observed_wall,
                           last_logged_tokens)
        last_global_tokens = counters[:tokens]
        last_global_wall = counters[:wall_ms]
      elsif active.empty?
        raise CaptureError, 'request ended without one completed request' unless completed == request_base[:completed] + 1
        last_observed_tokens, last_observed_wall, last_logged_tokens =
          record_progress!(rows, target_id, counters, request_base, sampled_at,
                           last_observed_tokens, last_observed_wall,
                           last_logged_tokens)
        raise CaptureError, 'final decode token count is not a 128-token boundary; choose a multiple-of-128 output length' unless
          (last_observed_tokens % SAMPLE_TOKENS).zero?
        rows.last['complete'] = true
        write_rows(output, rows)
        return {
          request_id: target_id,
          generated_tokens: last_observed_tokens,
          decode_wall_ms: last_observed_wall,
          snapshots: rows.length,
          output: output
        }
      else
        raise CaptureError, 'expected one active request; concurrent requests are not supported' unless active.length == 1
        request = active.first
        raise CaptureError, 'active request id changed during capture' unless request['id'] == target_id
        last_observed_tokens, last_observed_wall, last_logged_tokens =
          record_progress!(rows, target_id, counters, request_base, sampled_at,
                           last_observed_tokens, last_observed_wall,
                           last_logged_tokens)
        last_global_tokens = counters[:tokens]
        last_global_wall = counters[:wall_ms]
      end

      sleeper.call(interval_ms / 1000.0)
    end
  rescue CaptureError => error
    rows.last['truncated'] = true unless rows.empty?
    write_partial_if_available(output, rows)
    raise error
  rescue URI::InvalidURIError => error
    raise CaptureError, "invalid URL: #{error.message}"
  rescue IOError, SystemCallError => error
    rows.last['truncated'] = true unless rows.empty?
    write_partial_if_available(output, rows)
    raise CaptureError, "status request or output failed: #{error.class}: #{error.message}"
  end

  def record_progress!(rows, request_id, counters, request_base, sampled_at,
                       last_tokens, last_wall, last_logged_tokens)
    tokens = counters[:tokens] - request_base[:tokens]
    wall_ms = counters[:wall_ms] - request_base[:wall_ms]
    raise CaptureError, 'request decode token counter moved backwards' if tokens < last_tokens
    raise CaptureError, 'request decode wall moved backwards' if wall_ms < last_wall
    if tokens == last_tokens
      raise CaptureError, 'decode wall changed without decode-token progress' if wall_ms != last_wall
      return [tokens, wall_ms, last_logged_tokens]
    end

    expected = last_logged_tokens + SAMPLE_TOKENS
    if tokens == expected
      raise CaptureError, 'decode wall did not increase at token boundary' unless wall_ms > last_wall
      rows << row_for(request_id, tokens, wall_ms, sampled_at)
      last_logged_tokens = tokens
    elsif tokens > expected
      raise CaptureError, "missed 128-token boundary: expected #{expected}, observed #{tokens}"
    end
    [tokens, wall_ms, last_logged_tokens]
  end
  private_class_method :record_progress!

  def parse_status(body)
    status = body.is_a?(Hash) ? body : JSON.parse(body)
    raise CaptureError, 'native /status response must be a JSON object' unless status.is_a?(Hash)
    raise CaptureError, 'active_requests must be an array' unless status['active_requests'].is_a?(Array)
    raise CaptureError, 'requests must be an object' unless status['requests'].is_a?(Hash)
    status['active_requests'].each do |request|
      unless request.is_a?(Hash) && request['id'].is_a?(Integer) && request['id'].positive?
        raise CaptureError, 'each active request must have a positive integer id'
      end
    end
    status
  rescue JSON::ParserError => error
    raise CaptureError, "native /status returned malformed JSON: #{error.message}"
  end
  private_class_method :parse_status

  def extract_counters(status)
    metrics = status['metrics']
    raise CaptureError, 'native /status metrics must be an object' unless metrics.is_a?(Hash)
    tokens = metrics['decode_output_tokens']
    wall = metrics['decode_wall_ms']
    completed = status['requests']['completed']
    raise CaptureError, 'decode_output_tokens must be a non-negative integer' unless tokens.is_a?(Integer) && tokens >= 0
    raise CaptureError, 'decode_wall_ms must be finite and non-negative' unless wall.is_a?(Numeric) && wall.finite? && wall >= 0
    raise CaptureError, 'requests.completed must be a non-negative integer' unless completed.is_a?(Integer) && completed >= 0
    { tokens: tokens, wall_ms: wall.to_f, completed: completed }
  end
  private_class_method :extract_counters

  def row_for(request_id, tokens, wall_ms, sampled_at, complete: false)
    row = {
      'request_id' => request_id,
      'source' => 'native_status',
      'decode_output_tokens' => tokens,
      'decode_wall_ms' => wall_ms,
      'sampled_monotonic_ns' => sampled_at
    }
    row['complete'] = true if complete
    row
  end
  private_class_method :row_for

  def get_status(uri)
    response = Net::HTTP.start(uri.host, uri.port,
                              use_ssl: uri.scheme == 'https',
                              open_timeout: 5, read_timeout: 5) do |http|
      http.get(uri.request_uri)
    end
    unless response.is_a?(Net::HTTPSuccess)
      raise CaptureError, "native /status returned HTTP #{response.code}"
    end
    response.body
  rescue Net::OpenTimeout, Net::ReadTimeout, SocketError, OpenSSL::SSL::SSLError => error
    raise CaptureError, "native /status request failed: #{error.class}: #{error.message}"
  end
  private_class_method :get_status

  def clock_ns
    Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond)
  end
  private_class_method :clock_ns

  def sleep_seconds(seconds)
    sleep(seconds)
  end
  private_class_method :sleep_seconds

  def write_rows(path, rows)
    expanded = File.expand_path(path)
    FileUtils.mkdir_p(File.dirname(expanded))
    File.open(expanded, File::WRONLY | File::CREAT | File::EXCL, 0o644) do |file|
      rows.each { |row| file.write(JSON.generate(row)); file.write("\n") }
      file.flush
      file.fsync
    end
  rescue Errno::EEXIST
    raise CaptureError, "output already exists: #{expanded}"
  end
  private_class_method :write_rows

  def write_partial_if_available(path, rows)
    return if rows.empty? || File.exist?(File.expand_path(path))

    write_rows(path, rows)
  rescue CaptureError => error
    # A competing writer may create the destination between the existence
    # check and exclusive open. Preserve it; never retry by overwriting.
    raise unless error.message.start_with?('output already exists:')
  end
  private_class_method :write_partial_if_available
end

if $PROGRAM_NAME == __FILE__
  options = { interval_ms: 2, timeout_seconds: 3600 }
  parser = OptionParser.new do |opts|
    opts.banner = 'Usage: ruby iq3_status_capture.rb --url URL --output FILE [options]'
    opts.on('--url URL', 'Native Splash /status URL') { |value| options[:url] = value }
    opts.on('--output FILE', 'New JSONL output path (never overwrites)') { |value| options[:output] = value }
    opts.on('--interval-ms N', Float, 'Polling interval (default 2)') { |value| options[:interval_ms] = value }
    opts.on('--timeout-seconds N', Float, 'Overall timeout (default 3600)') { |value| options[:timeout_seconds] = value }
  end

  begin
    parser.parse!
    raise IQ3StatusCapture::CaptureError, parser.to_s unless options[:url] && options[:output]
    report = IQ3StatusCapture.capture(**options)
    puts JSON.pretty_generate(report)
  rescue IQ3StatusCapture::CaptureError, OptionParser::ParseError => error
    warn error.message
    exit 2
  end
end
