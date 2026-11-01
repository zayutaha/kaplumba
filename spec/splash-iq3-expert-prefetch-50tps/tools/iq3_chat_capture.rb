#!/usr/bin/env ruby
# frozen_string_literal: true

# OpenAI-compatible streaming client for reproducible single-request receipts.
# The request uses stream_options.include_usage and requires the trailing usage
# chunk and [DONE]. It never changes the server. Content timings are SSE content
# arrival times, not token IDs or per-token times. Physical counters come from
# iq3_storage_sample.rb and are system-wide device bytes including background
# and kernel I/O, not per-process or NAND/media-internal traffic.
# Reasoning effort is omitted unless explicitly requested; an omitted value
# leaves the server's inherited/default behavior unknown and unforced.

require 'digest'
require 'json'
require 'net/http'
require 'optparse'
require 'time'
require 'uri'

require_relative 'iq3_storage_sample'

module IQ3ChatCapture
  module_function

  MAX_RAW_BYTES = 16 * 1024 * 1024
  READ_TIMEOUT_SECONDS = 300
  OPEN_TIMEOUT_SECONDS = 10
  USAGE_SCOPE = 'OpenAI-compatible final stream usage; prompt_tokens and completion_tokens from usage chunk'.freeze
  REASONING_EFFORTS = %w[none minimal low medium high max xhigh].freeze

  class Error < StandardError
    attr_reader :status_code

    def initialize(message, status_code: nil)
      super(message)
      @status_code = status_code
    end
  end

  class SSEParser
    attr_reader :done_seen

    def initialize(max_bytes: MAX_RAW_BYTES, &on_data)
      @max_bytes = max_bytes
      @on_data = on_data
      @buffer = +''
      @buffer.force_encoding(Encoding::BINARY)
      @bytes = 0
      @done_seen = false
    end

    def feed(chunk)
      @bytes += chunk.bytesize
      raise Error, "SSE body exceeds #{@max_bytes} bytes" if @bytes > @max_bytes
      @buffer << chunk.b
      loop do
        match = @buffer.match(/\r\n\r\n|\n\n|\r\r/)
        break unless match

        frame = @buffer.slice!(0, match.end(0))
        frame = frame.byteslice(0, frame.bytesize - match[0].bytesize)
        dispatch(frame)
      end
    end

    def finish!
      raise Error, 'truncated SSE: unterminated final event' unless @buffer.empty?
      raise Error, 'incomplete SSE: missing [DONE]' unless @done_seen
    end

    private

    def dispatch(frame)
      data = []
      frame.force_encoding(Encoding::UTF_8).split(/\r\n|\n|\r/, -1).each do |line|
        next if line.empty? || line.start_with?(':')
        field, value = line.split(':', 2)
        value = value.to_s.sub(/\A /, '')
        data << value if field == 'data'
      end
      return if data.empty?

      payload = data.join("\n")
      if payload == '[DONE]'
        raise Error, 'duplicate [DONE] event' if @done_seen
        @done_seen = true
        @on_data.call(:done, nil)
        return
      end
      raise Error, 'SSE data arrived after [DONE]' if @done_seen
      @on_data.call(:data, payload)
    end
  end

  def validate_config!(config)
    required = %i[url model prompt workload_id mode replicate_id arm max_tokens seed raw_path receipt_path campaign_path storage_device]
    missing = required.reject { |key| config.key?(key) && !config[key].nil? }
    raise Error, "missing required fields: #{missing.join(', ')}" unless missing.empty?
    raise Error, 'invalid model id' unless config[:model].is_a?(String) && !config[:model].empty?
    raise Error, 'prompt must be nonempty UTF-8 text' unless config[:prompt].is_a?(String) && !config[:prompt].empty? && config[:prompt].valid_encoding?
    %i[workload_id replicate_id arm].each do |key|
      raise Error, "invalid #{key}" unless config[key].is_a?(String) && config[key].match?(/\A[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}\z/)
    end
    raise Error, 'mode must be greedy or sampled' unless %w[greedy sampled].include?(config[:mode])
    raise Error, 'max_tokens must be a positive integer' unless config[:max_tokens].is_a?(Integer) && config[:max_tokens].positive?
    raise Error, 'seed must be a nonnegative integer' unless config[:seed].is_a?(Integer) && config[:seed] >= 0
    unless config[:storage_device] == 'none' || (config[:storage_device].is_a?(String) && config[:storage_device].match?(/\Adisk\d+\z/))
      raise Error, 'storage device must be a whole-disk BSD name or none'
    end
    uri = URI.parse(config[:url])
    raise Error, 'URL must be an HTTP(S) endpoint with host and no credentials' unless %w[http https].include?(uri.scheme) && uri.host && !uri.userinfo
    if config[:mode] == 'greedy'
      raise Error, 'greedy mode requires temperature=0 and top_p=1.0; top_k is omitted' unless config[:temperature] == 0.0 && config[:top_p] == 1.0 && config[:top_k].nil?
    else
      raise Error, 'temperature must be positive for sampled mode' unless config[:temperature].is_a?(Numeric) && config[:temperature].positive?
      raise Error, 'top_p must be in (0, 1] for sampled mode' unless config[:top_p].is_a?(Numeric) && config[:top_p] > 0.0 && config[:top_p] <= 1.0
      raise Error, 'top_k must be positive integer or nil' unless config[:top_k].nil? || (config[:top_k].is_a?(Integer) && config[:top_k].positive?)
    end
    if config[:reasoning_effort] && !REASONING_EFFORTS.include?(config[:reasoning_effort])
      raise Error, "reasoning_effort must be one of #{REASONING_EFFORTS.join(', ')}"
    end
    uri
  rescue URI::InvalidURIError => e
    raise Error, "invalid endpoint URL: #{e.message}"
  end

  def parameters(config)
    values = {
      max_tokens: config[:max_tokens], seed: config[:seed],
      temperature: config[:temperature], top_p: config[:top_p], top_k: config[:top_k],
      stream: true, stream_options: { include_usage: true }
    }
    values[:reasoning_effort] = config[:reasoning_effort] if config[:reasoning_effort]
    values
  end

  def prompt_sha256(prompt)
    Digest::SHA256.hexdigest(prompt.encode(Encoding::UTF_8).b)
  end

  def campaign_identity(config)
    {
      workload_id: config[:workload_id], mode: config[:mode], arm: config[:arm],
      model: config[:model], prompt_sha256: prompt_sha256(config[:prompt]),
      parameters: parameters(config), endpoint: config[:url],
      throughput_clock: config[:native_status] ? 'native_status' : 'sse_event_diagnostics_only',
      storage_mode: config[:storage_device] == 'none' ? 'no_counter' : 'sampled_device_counter',
      storage_device: config[:storage_device]
    }
  end

  def validate_campaign!(path, identity, replicate_id)
    return unless File.exist?(path)
    expected = JSON.parse(JSON.generate(identity))
    entries = File.readlines(path, chomp: true).reject(&:empty?).each_with_index.map do |line, index|
      JSON.parse(line)
    rescue JSON::ParserError => e
      raise Error, "campaign #{path}:#{index + 1} malformed JSON: #{e.message}"
    end
    entries.each do |entry|
      raise Error, "campaign #{path}: incomplete or unsupported entry" unless entry.is_a?(Hash) && entry['type'] == 'capture' && entry['complete'] == true
      same_series = %w[workload_id mode arm storage_mode].all? { |key| entry[key] == expected[key] }
      next unless same_series
      drift_keys = %w[model prompt_sha256 parameters endpoint storage_device throughput_clock]
      drift = drift_keys.find { |key| entry[key] != expected[key] }
      raise Error, "campaign identity drift for #{identity[:workload_id]}/#{identity[:mode]}: #{drift}" if drift
      raise Error, "duplicate replicate id #{replicate_id} in campaign" if entry['replicate_id'] == replicate_id
    end
  rescue Errno::EACCES => e
    raise Error, "cannot read campaign: #{e.message}"
  end

  def wall_now
    Time.now.utc.iso8601(9)
  end

  def mono_now_ns
    (Process.clock_gettime(Process::CLOCK_MONOTONIC) * 1_000_000_000).round
  end

  def live_storage_reader(device)
    info = IQ3StorageSample.read_device_info(device)
    identity = IQ3StorageSample.device_identity!(info, device)
    lambda do
      sample = IQ3StorageSample.sample_once(device, identity)
      {
        device: device, media_name: identity[:media_name],
        device_tree_path: identity[:device_tree_path], registry_id: sample[:registry_id],
        cumulative_read_bytes: sample[:counter_bytes],
        source: 'IOKit IOBlockStorageDriver Statistics / Bytes (Read)',
        counter_unit: 'bytes',
        scope: 'system-wide selected whole physical-device block I/O; includes background and kernel activity',
        process_attribution: false, media_internal_traffic_attributed: false,
        timestamp_utc: wall_now
      }
    end
  end

  # The block-storage read is synchronous in the chat/SSE thread. Define the
  # snapshot's sample time as the monotonic read-completion observation point;
  # the physical counter acquisition itself spans the recorded bracket.
  def read_storage_snapshot(storage_reader, clock)
    started = clock[:mono].call
    sample = storage_reader.call
    finished = clock[:mono].call
    raise Error, 'storage read monotonic bracket moved backwards' if finished < started
    sample = sample.dup
    sample[:read_started_monotonic_ns] = started
    sample[:read_finished_monotonic_ns] = finished
    sample[:sample_monotonic_ns] = finished
    sample[:sampling_overhead_ns] = finished - started
    sample
  end

  def native_status_snapshot(chat_uri, http_factory: nil)
    uri = chat_uri.dup
    uri.path = '/status'
    uri.query = nil
    http = http_factory ? http_factory.call(uri) : build_http(uri)
    response = http.start { |session| session.get(uri.request_uri) }
    raise Error.new("native status HTTP #{response.code}, expected 200", status_code: response.code.to_i) unless response.code.to_i == 200
    payload = JSON.parse(response.body)
    metrics = payload.fetch('metrics')
    requests = payload.fetch('requests')
    http_requests = payload.fetch('http').fetch('requests')
    snapshot = {
      decode_output_tokens: metrics.fetch('decode_output_tokens'),
      decode_wall_ms: metrics.fetch('decode_wall_ms'),
      completed_requests: requests.fetch('completed'),
      active_requests: http_requests.fetch('active')
    }
    unless snapshot[:decode_output_tokens].is_a?(Integer) && snapshot[:decode_output_tokens] >= 0 &&
           snapshot[:decode_wall_ms].is_a?(Numeric) && snapshot[:decode_wall_ms] >= 0 &&
           snapshot[:completed_requests].is_a?(Integer) && snapshot[:completed_requests] >= 0 &&
           snapshot[:active_requests].is_a?(Integer) && snapshot[:active_requests] >= 0
      raise Error, 'native status has invalid decode/request counters'
    end
    snapshot
  rescue JSON::ParserError, KeyError, TypeError => e
    raise Error, "malformed native status: #{e.message}"
  end

  def native_throughput_summary(before, after, completion_tokens)
    raise Error, 'native status boundary has active requests' unless before[:active_requests].zero? && after[:active_requests].zero?
    raise Error, 'native completed-request delta must equal one' unless after[:completed_requests] - before[:completed_requests] == 1
    token_delta = after[:decode_output_tokens] - before[:decode_output_tokens]
    wall_delta = after[:decode_wall_ms] - before[:decode_wall_ms]
    raise Error, 'native decode counters moved backwards' if token_delta.negative? || wall_delta.negative?
    raise Error, 'native emitted-token delta differs from response usage' unless token_delta == completion_tokens
    raise Error, 'native decode-wall delta must be positive' unless wall_delta.positive?
    {
      clock: 'native /status per-request counter deltas',
      output_tokens: token_delta,
      decode_wall_ms: wall_delta,
      tokens_per_second: token_delta * 1000.0 / wall_delta,
      ttft_excluded: true,
      before: before,
      after: after
    }
  end

  def sampled_storage_summary(before, first_output, after, total_change, first_window, last_window, overhead, first_output_mono)
    {
      mode: 'sampled_device_counter', device: before[:device], sampled: true,
      source: before[:source], counter_unit: 'bytes', scope: before[:scope],
      process_attribution: false, media_internal_traffic_attributed: false,
      before: before, after: after, first_generated_output: first_output,
      delta_read_bytes: total_change[:delta_bytes], counter_reset: total_change[:counter_reset],
      before_request_snapshot_to_first_generated_output_snapshot_delta_read_bytes: first_window[:delta_bytes],
      before_request_snapshot_to_first_generated_output_snapshot_counter_reset: first_window[:counter_reset],
      before_request_snapshot_monotonic_ns: before[:sample_monotonic_ns],
      first_generated_output_snapshot_monotonic_ns: first_output[:sample_monotonic_ns],
      first_generated_output_snapshot_to_completion_snapshot_delta_read_bytes: last_window[:delta_bytes],
      first_generated_output_snapshot_to_completion_snapshot_counter_reset: last_window[:counter_reset],
      completion_snapshot_monotonic_ns: after[:sample_monotonic_ns],
      first_generated_output_event_to_snapshot_lag_ns: first_output[:sample_monotonic_ns] - first_output_mono,
      synchronous_sampling_overhead_ns: overhead,
      synchronous_sampling_overhead_ns_by_snapshot: {
        before_request: before[:sampling_overhead_ns],
        first_generated_output: first_output[:sampling_overhead_ns],
        completion: after[:sampling_overhead_ns]
      },
      synchronous_sampling_overhead_in_request_thread: true,
      snapshot_timing: 'sample_monotonic_ns is the read-completion observation point; the physical counter read spans read_started_monotonic_ns..read_finished_monotonic_ns and is not atomic with the SSE event',
      windows: 'counter deltas use the recorded snapshot sample_monotonic_ns endpoints, not SSE event timestamps'
    }
  end

  def request_body(config)
    body = {
      model: config[:model],
      messages: [{ role: 'user', content: config[:prompt] }],
      stream: true,
      stream_options: { include_usage: true },
      max_tokens: config[:max_tokens], temperature: config[:temperature],
      top_p: config[:top_p], seed: config[:seed]
    }
    body[:top_k] = config[:top_k] unless config[:top_k].nil?
    body[:reasoning_effort] = config[:reasoning_effort] if config[:reasoning_effort]
    body
  end

  def validate_usage!(usage)
    raise Error, 'missing OpenAI usage chunk' unless usage.is_a?(Hash)
    %w[prompt_tokens completion_tokens total_tokens].each do |key|
      unless usage[key].is_a?(Integer) && usage[key] >= 0
        raise Error, "usage missing valid #{key} integer"
      end
    end
    unless usage['prompt_tokens'] + usage['completion_tokens'] == usage['total_tokens']
      raise Error, 'usage token counts do not add up'
    end
    usage
  end

  def execute(config, storage_reader: nil, raw_io:, clock: nil, http_factory: nil, native_status_reader: nil)
    uri = validate_config!(config)
    identity = campaign_identity(config)
    validate_campaign!(config[:campaign_path], identity, config[:replicate_id])
    raise Error, "receipt path already exists: #{config[:receipt_path]}" if File.exist?(config[:receipt_path])
    clock ||= { wall: method(:wall_now), mono: method(:mono_now_ns) }
    counter_enabled = config[:storage_device] != 'none'
    storage_reader ||= live_storage_reader(config[:storage_device]) if counter_enabled
    if config[:native_status]
      native_status_reader ||= -> { native_status_snapshot(uri, http_factory: http_factory) }
    end

    native_before = native_status_reader.call if native_status_reader
    if native_before && !native_before.fetch(:active_requests).zero?
      raise Error, 'native status before request has active requests'
    end
    before = read_storage_snapshot(storage_reader, clock) if counter_enabled
    request_started_wall = clock[:wall].call
    request_started_mono = clock[:mono].call
    parser = nil
    state = { response_id: nil, response_model: nil, usage: nil, finish_reason: nil,
              first_generated_output_wall: nil, last_generated_output_wall: nil,
              first_generated_output_mono: nil, last_generated_output_mono: nil, data_events: 0,
              first_generated_output_channels: nil, last_generated_output_channels: nil,
              first_generated_output_storage: nil, raw_bytes: 0, raw_digest: Digest::SHA256.new }
    parser = SSEParser.new do |kind, payload|
      next if kind == :done
      consume_chunk!(payload, state, config, clock, counter_enabled ? storage_reader : nil)
    end

    request = Net::HTTP::Post.new(uri.request_uri.empty? ? '/' : uri.request_uri)
    request['Content-Type'] = 'application/json'
    request['Accept'] = 'text/event-stream'
    request['Cache-Control'] = 'no-cache'
    if config[:api_key] && !config[:api_key].empty?
      request['Authorization'] = "Bearer #{config[:api_key]}"
    end
    request.body = JSON.generate(request_body(config))

    status = nil
    response_content_type = nil
    response_ended_wall = nil
    response_ended_mono = nil
    after = nil
    begin
      http = http_factory ? http_factory.call(uri) : build_http(uri)
      http.start do |session|
        session.request(request) do |response|
          status = response.code.to_i
          response_content_type = response['content-type']
          response.read_body do |chunk|
            state[:raw_bytes] += chunk.bytesize
            raise Error, "raw SSE exceeds #{MAX_RAW_BYTES} bytes" if state[:raw_bytes] > MAX_RAW_BYTES
            raw_io.write(chunk)
            state[:raw_digest].update(chunk)
            parser.feed(chunk) if status == 200 && response_content_type.to_s.downcase.start_with?('text/event-stream')
          end
        end
      end
      raise Error.new("HTTP status #{status}, expected 200", status_code: status) unless status == 200
      unless response_content_type.to_s.downcase.start_with?('text/event-stream')
        raise Error.new("expected text/event-stream, received #{response_content_type.inspect}", status_code: status)
      end
      parser.finish!
      raise Error, 'stream ended without generated reasoning or visible content' unless state[:first_generated_output_mono]
      raise Error, 'stream ended without a finish_reason' unless state[:finish_reason]
      usage = validate_usage!(state[:usage])
      response_ended_wall = clock[:wall].call
      response_ended_mono = clock[:mono].call
      native_after = native_status_reader.call if native_status_reader
      after = read_storage_snapshot(storage_reader, clock) if counter_enabled
    ensure
      after ||= read_storage_snapshot(storage_reader, clock) if counter_enabled
    end
    native_throughput = native_throughput_summary(native_before, native_after, usage['completion_tokens']) if native_before
    if counter_enabled
      validate_storage_identity!(before, after)
      validate_storage_identity!(before, state[:first_generated_output_storage]) if state[:first_generated_output_storage]
      counter_change = IQ3StorageSample.counter_delta(before.fetch(:cumulative_read_bytes), after.fetch(:cumulative_read_bytes))
      first_generated_output_sample = state[:first_generated_output_storage]
      prefill_change = IQ3StorageSample.counter_delta(before.fetch(:cumulative_read_bytes), first_generated_output_sample.fetch(:cumulative_read_bytes))
      decode_change = IQ3StorageSample.counter_delta(first_generated_output_sample.fetch(:cumulative_read_bytes), after.fetch(:cumulative_read_bytes))
      storage_read_overhead_ns = [before, first_generated_output_sample, after].sum { |sample| sample.fetch(:sampling_overhead_ns) }
      storage_counter = sampled_storage_summary(before, first_generated_output_sample, after,
        counter_change, prefill_change, decode_change, storage_read_overhead_ns,
        state[:first_generated_output_mono])
    else
      storage_counter = {
        mode: 'no_counter', device: nil, sampled: false,
        source: nil, counter_unit: nil, scope: 'unsampled; physical-device counter reads disabled',
        process_attribution: false, media_internal_traffic_attributed: false,
        snapshots: nil, delta_read_bytes: nil,
        sampling_overhead_ns: nil,
        note: 'No device counter read was attempted; byte activity and counter-read overhead are unsampled.'
      }
    end
    summary = {
      type: 'capture', complete: true,
      workload_id: config[:workload_id], replicate_id: config[:replicate_id], arm: config[:arm],
      mode: config[:mode], model: config[:model], response_model: state[:response_model],
      response_id: state[:response_id], endpoint: config[:url], http_status: status,
      storage_mode: identity[:storage_mode], storage_device: config[:storage_device],
      response_content_type: response_content_type,
      prompt_sha256: identity[:prompt_sha256], prompt_hash_scope: 'exact UTF-8 user prompt string sent in messages[0].content',
      parameters: parameters(config), usage: usage,
      input_tokens: usage['prompt_tokens'], completion_tokens: usage['completion_tokens'],
      usage_source: USAGE_SCOPE, finish_reason: state[:finish_reason],
      reasoning_effort: {
        value: config[:reasoning_effort], sent_explicitly: !config[:reasoning_effort].nil?,
        source: config[:reasoning_effort] ? 'explicit --reasoning-effort request parameter' : 'omitted; server default/inherited behavior is unknown and not forced'
      },
      request_started_utc: request_started_wall, request_started_monotonic_ns: request_started_mono,
      first_generated_output_utc: state[:first_generated_output_wall], first_generated_output_monotonic_ns: state[:first_generated_output_mono],
      last_generated_output_utc: state[:last_generated_output_wall], last_generated_output_monotonic_ns: state[:last_generated_output_mono],
      response_done_utc: response_ended_wall, response_done_monotonic_ns: response_ended_mono,
      request_to_first_generated_output_ns: state[:first_generated_output_mono] - request_started_mono,
      first_to_last_generated_output_ns: state[:last_generated_output_mono] - state[:first_generated_output_mono],
      first_generated_output_channels: state[:first_generated_output_channels],
      last_generated_output_channels: state[:last_generated_output_channels],
      timing_scope: 'first and last nonempty SSE delta.reasoning_content or delta.content event arrivals; events are not assumed to equal one token',
      throughput_clock: identity[:throughput_clock], native_throughput: native_throughput,
      storage_counter: storage_counter,
      raw_sse: { path: config[:raw_path], bytes: state[:raw_bytes], sha256: state[:raw_digest].hexdigest,
                 receipt_scope: 'exact HTTP response body bytes after HTTP transfer decoding' }
    }
    summary
  rescue Net::OpenTimeout, Net::ReadTimeout, IOError, SystemCallError, SocketError => e
    raise Error.new("chat capture transport failed: #{e.class}: #{e.message}", status_code: status)
  end

  def consume_chunk!(payload, state, config, clock, storage_reader)
    parsed = JSON.parse(payload)
    raise Error, 'SSE data must decode to an object' unless parsed.is_a?(Hash)
    raise Error, 'unexpected SSE object type' unless parsed['object'] == 'chat.completion.chunk'
    id = parsed['id']
    model = parsed['model']
    raise Error, 'chunk missing response id' unless id.is_a?(String) && !id.empty?
    raise Error, 'chunk missing response model' unless model.is_a?(String) && !model.empty?
    if state[:response_id] && id != state[:response_id]
      raise Error, 'SSE response id drift'
    end
    if state[:response_model] && model != state[:response_model]
      raise Error, 'SSE response model drift'
    end
    raise Error, "response model #{model.inspect} differs from requested #{config[:model].inspect}" unless model == config[:model]
    state[:response_id] ||= id
    state[:response_model] ||= model
    raise Error, 'usage chunk must be final before [DONE]' if state[:usage]

    choices = parsed['choices']
    raise Error, 'chunk choices must be an array' unless choices.is_a?(Array)
    usage = parsed['usage']
    if usage
      raise Error, 'duplicate usage chunk' if state[:usage]
      raise Error, 'usage chunk must follow finish_reason' unless state[:finish_reason]
      state[:usage] = usage
      raise Error, 'usage chunk must have no choices' unless choices.empty?
      return
    end
    raise Error, 'chunk arrived after finish_reason' if state[:finish_reason]
    raise Error, 'empty-choice chunk has no usage' if choices.empty?
    choices.each do |choice|
      raise Error, 'invalid choice object' unless choice.is_a?(Hash) && choice['index'] == 0
      delta = choice['delta']
      raise Error, 'choice missing delta object' unless delta.is_a?(Hash)
      generated_channels = %w[reasoning_content content].select do |channel|
        value = delta[channel]
        raise Error, "streamed #{channel} must be a string or null" if value && !value.is_a?(String)
        value && !value.empty?
      end
      unless generated_channels.empty?
        timestamp_wall = clock[:wall].call
        timestamp_mono = clock[:mono].call
        state[:first_generated_output_wall] ||= timestamp_wall
        state[:first_generated_output_mono] ||= timestamp_mono
        state[:first_generated_output_channels] ||= generated_channels
        state[:last_generated_output_wall] = timestamp_wall
        state[:last_generated_output_mono] = timestamp_mono
        state[:last_generated_output_channels] = generated_channels
        if storage_reader
          state[:first_generated_output_storage] ||= read_storage_snapshot(storage_reader, clock)
        end
      end
      finish_reason = choice['finish_reason']
      if finish_reason
        raise Error, 'duplicate finish_reason' if state[:finish_reason]
        state[:finish_reason] = finish_reason
      end
    end
    state[:data_events] += 1
  rescue JSON::ParserError => e
    raise Error, "malformed SSE JSON: #{e.message}"
  end

  def validate_storage_identity!(before, after)
    %i[device registry_id source counter_unit].each do |key|
      raise Error, "storage counter identity changed during request: #{key}" unless before[key] == after[key]
    end
  end

  def build_http(uri)
    http = Net::HTTP.new(uri.host, uri.port, nil)
    http.use_ssl = uri.scheme == 'https'
    http.open_timeout = OPEN_TIMEOUT_SECONDS
    http.read_timeout = READ_TIMEOUT_SECONDS
    http
  end

  def write_json_exclusive(path, value)
    File.open(path, 'wx') { |file| file.write(JSON.pretty_generate(value)); file.write("\n") }
  rescue Errno::EEXIST
    raise Error, "output already exists: #{path}"
  end

  def validate_output_paths!(config)
    paths = %i[raw_path receipt_path campaign_path].map { |key| File.expand_path(config.fetch(key)) }
    raise Error, 'raw, receipt, and campaign paths must be distinct' unless paths.uniq.length == paths.length
    %i[raw_path receipt_path].each do |key|
      path = config.fetch(key)
      raise Error, "output already exists: #{path}" if File.exist?(path)
    end
    true
  end

  def append_campaign(path, summary)
    File.open(path, 'a') { |file| file.puts(JSON.generate(summary)) }
  end

  def config_from_options(options)
    mode = options.fetch(:mode)
    default_temp = mode == 'greedy' ? 0.0 : 0.7
    default_p = mode == 'greedy' ? 1.0 : 0.8
    default_k = mode == 'greedy' ? nil : 20
    temperature = options[:temperature] || default_temp
    top_p = options[:top_p] || default_p
    top_k = options.key?(:top_k) ? options[:top_k] : default_k
    {
      url: options.fetch(:url), model: options.fetch(:model),
      prompt: File.binread(options.fetch(:prompt_file)).force_encoding(Encoding::UTF_8),
      workload_id: options.fetch(:workload), mode: mode,
      replicate_id: options.fetch(:replicate), arm: options.fetch(:arm, 'baseline'),
      max_tokens: options.fetch(:max_tokens), seed: options.fetch(:seed),
      raw_path: options.fetch(:raw), receipt_path: options.fetch(:receipt), campaign_path: options.fetch(:campaign),
      storage_device: options.fetch(:storage_device), api_key: options[:api_key],
      native_status: options.fetch(:native_status, false),
      reasoning_effort: options[:reasoning_effort],
      temperature: temperature, top_p: top_p, top_k: top_k
    }
  end

  def run(argv)
    options = { max_tokens: 1024, seed: 42, arm: 'baseline', storage_device: 'disk0' }
    parser = OptionParser.new do |o|
      o.banner = 'Usage: iq3_chat_capture.rb --url URL --model ID --prompt-file PATH --workload ID --mode greedy|sampled --replicate ID --raw PATH --receipt PATH --campaign PATH'
      o.on('--url URL', 'OpenAI-compatible /v1/chat/completions endpoint') { |v| options[:url] = v }
      o.on('--model ID', 'Exact expected model id') { |v| options[:model] = v }
      o.on('--prompt-file PATH', 'Frozen UTF-8 user prompt') { |v| options[:prompt_file] = v }
      o.on('--workload ID', 'Frozen workload identifier') { |v| options[:workload] = v }
      o.on('--mode MODE', 'greedy or sampled') { |v| options[:mode] = v }
      o.on('--temperature FLOAT', Float, 'Sampling temperature') { |v| options[:temperature] = v }
      o.on('--top-p FLOAT', Float, 'Top-p sampling cutoff') { |v| options[:top_p] = v }
      o.on('--top-k N', Integer, 'Top-k sampling cutoff') { |v| options[:top_k] = v }
      o.on('--replicate ID', 'Unique replicate identity') { |v| options[:replicate] = v }
      o.on('--arm ID', 'Baseline/treatment label (default baseline)') { |v| options[:arm] = v }
      o.on('--max-tokens N', Integer, 'Generation cap (default 1024)') { |v| options[:max_tokens] = v }
      o.on('--seed N', Integer, 'Sampling seed (default 42)') { |v| options[:seed] = v }
      o.on('--reasoning-effort LEVEL', "Optional explicit effort (#{REASONING_EFFORTS.join('|')}); omitted preserves server default") { |v| options[:reasoning_effort] = v }
      o.on('--storage-device ID', 'Whole internal SSD, e.g. disk0; use none for no-counter control (default disk0)') { |v| options[:storage_device] = v }
      o.on('--native-status', 'Bracket one isolated request with native /status decode counters and report exact decode tok/s') { options[:native_status] = true }
      o.on('--raw PATH', 'Exclusive raw SSE body output path') { |v| options[:raw] = v }
      o.on('--receipt PATH', 'Exclusive derived JSON receipt path') { |v| options[:receipt] = v }
      o.on('--campaign PATH', 'Append-only JSONL campaign ledger') { |v| options[:campaign] = v }
      o.on('--api-key-env NAME', 'Read bearer token from this environment variable') { |v| options[:api_key] = ENV.fetch(v) }
    end
    parser.parse!(argv)
    required = %i[url model prompt_file workload mode replicate raw receipt campaign]
    raise parser.to_s unless argv.empty? && required.all? { |key| options[key] }
    config = config_from_options(options)
    validate_output_paths!(config)
    File.open(config[:raw_path], 'wx') do |raw_io|
      summary = execute(config, raw_io: raw_io)
      write_json_exclusive(config[:receipt_path], summary)
      append_campaign(config[:campaign_path], summary)
      puts JSON.pretty_generate(summary)
    end
  rescue StandardError => e
    warn e.message
    exit 1
  end
end

if $PROGRAM_NAME == __FILE__
  IQ3ChatCapture.run(ARGV)
end
