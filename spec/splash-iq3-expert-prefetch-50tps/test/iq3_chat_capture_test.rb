# frozen_string_literal: true

require 'minitest/autorun'
require 'json'
require 'fileutils'
require 'socket'
require 'stringio'
require 'tmpdir'
require 'timeout'

require_relative '../tools/iq3_chat_capture'

class IQ3ChatCaptureTest < Minitest::Test
  def setup
    @tmp = Dir.mktmpdir('iq3-chat-capture')
    @campaign = File.join(@tmp, 'campaign.jsonl')
    @raw_path = File.join(@tmp, 'raw.sse')
    @receipt_path = File.join(@tmp, 'receipt.json')
    @config = {
      url: nil, model: 'fixture-model', prompt: "Frozen prompt\n",
      workload_id: 'workload-a', mode: 'greedy', replicate_id: 'rep-01', arm: 'baseline',
      max_tokens: 32, seed: 42, temperature: 0.0, top_p: 1.0, top_k: nil,
      raw_path: @raw_path, receipt_path: @receipt_path, campaign_path: @campaign,
      storage_device: 'disk0'
    }
  end

  def teardown
    FileUtils.remove_entry(@tmp) if File.exist?(@tmp)
  end

  def test_success_counts_reasoning_prefix_and_visible_content_for_output_timing
    body = valid_sse
    request_seen = nil
    with_server(body) do |url|
      @config[:url] = url
      result, raw = execute
      request_seen = @server_request
      assert_equal 200, result[:http_status]
      assert_equal 9, result[:input_tokens]
      assert_equal 2, result[:completion_tokens]
      assert_equal Digest::SHA256.hexdigest(@config[:prompt]), result[:prompt_sha256]
      assert_equal 100, result[:request_to_first_generated_output_ns]
      assert_equal 400, result[:first_to_last_generated_output_ns]
      assert_equal 1_100, result[:first_generated_output_monotonic_ns]
      assert_equal 1_500, result[:last_generated_output_monotonic_ns]
      assert_equal ['reasoning_content'], result[:first_generated_output_channels]
      assert_equal ['content'], result[:last_generated_output_channels]
      assert_equal body, raw
      assert_equal Digest::SHA256.hexdigest(body), result.dig(:raw_sse, :sha256)
      assert_equal 40, result.dig(:storage_counter, :delta_read_bytes)
      assert_equal 10, result.dig(:storage_counter, :before_request_snapshot_to_first_generated_output_snapshot_delta_read_bytes)
      assert_equal 30, result.dig(:storage_counter, :first_generated_output_snapshot_to_completion_snapshot_delta_read_bytes)
      assert_equal [950, 1_300, 1_800], %i[before_request_snapshot_monotonic_ns first_generated_output_snapshot_monotonic_ns completion_snapshot_monotonic_ns].map { |key| result.dig(:storage_counter, key) }
      assert_equal 200, result.dig(:storage_counter, :first_generated_output_event_to_snapshot_lag_ns)
      assert_equal 250, result.dig(:storage_counter, :synchronous_sampling_overhead_ns)
      assert_equal({ before_request: 50, first_generated_output: 100, completion: 100 }, result.dig(:storage_counter, :synchronous_sampling_overhead_ns_by_snapshot))
      assert_equal [900, 1_200, 1_700], %i[before first_generated_output after].map { |key| result.dig(:storage_counter, key, :read_started_monotonic_ns) }
      assert_equal [950, 1_300, 1_800], %i[before first_generated_output after].map { |key| result.dig(:storage_counter, key, :read_finished_monotonic_ns) }
      assert_equal true, result.dig(:storage_counter, :synchronous_sampling_overhead_in_request_thread)
      assert_match(/not atomic with the SSE event/, result.dig(:storage_counter, :snapshot_timing))
      assert_equal 'system-wide selected whole physical-device block I/O; includes background and kernel activity', result.dig(:storage_counter, :scope)
      assert_equal false, result.dig(:storage_counter, :process_attribution)
      assert_equal true, request_seen.fetch('stream_options').fetch('include_usage')
      refute request_seen.key?('reasoning_effort')
      assert_equal({ value: nil, sent_explicitly: false,
                     source: 'omitted; server default/inherited behavior is unknown and not forced' }, result[:reasoning_effort])
      assert_equal 'fixture-model', request_seen['model']
      assert_equal 42, request_seen['seed']
      assert_equal 'text/event-stream', @response_headers['content-type']
    end
  end

  def test_explicit_reasoning_effort_is_sent_and_receipted
    @config[:reasoning_effort] = 'high'
    with_server(valid_sse) do
      result, = execute
      assert_equal 'high', @server_request['reasoning_effort']
      assert_equal({ value: 'high', sent_explicitly: true,
                     source: 'explicit --reasoning-effort request parameter' }, result[:reasoning_effort])
      assert_equal 'high', result.dig(:parameters, :reasoning_effort)
    end
  end

  def test_rejects_unknown_explicit_reasoning_effort
    @config[:url] = 'http://127.0.0.1:9/v1/chat/completions'
    @config[:reasoning_effort] = 'automatic'
    error = assert_raises(IQ3ChatCapture::Error) { IQ3ChatCapture.validate_config!(@config) }
    assert_match(/reasoning_effort must be one of/, error.message)
  end

  def test_no_counter_mode_preserves_chat_timing_and_never_calls_storage_reader
    @config[:storage_device] = 'none'
    with_server(valid_sse) do
      result, raw = execute(storage_reader: -> { raise 'no-counter mode attempted a device read' }, clock: no_counter_clock)
      assert_equal valid_sse, raw
      assert_equal 100, result[:request_to_first_generated_output_ns]
      assert_equal 400, result[:first_to_last_generated_output_ns]
      assert_equal 1_100, result[:first_generated_output_monotonic_ns]
      assert_equal 1_500, result[:last_generated_output_monotonic_ns]
      assert_equal 'no_counter', result[:storage_mode]
      assert_equal 'none', result[:storage_device]
      assert_equal 'no_counter', result.dig(:storage_counter, :mode)
      assert_equal false, result.dig(:storage_counter, :sampled)
      assert_equal 'unsampled; physical-device counter reads disabled', result.dig(:storage_counter, :scope)
      refute result.dig(:storage_counter).key?(:before)
      refute result.dig(:storage_counter).key?(:first_generated_output)
      refute result.dig(:storage_counter).key?(:after)
      assert_nil result.dig(:storage_counter, :sampling_overhead_ns)
    end
  end

  def test_native_status_clock_uses_decode_counter_deltas_and_separates_ttft
    @config[:storage_device] = 'none'
    @config[:native_status] = true
    snapshots = [
      { decode_output_tokens: 12, decode_wall_ms: 500, completed_requests: 4, active_requests: 0 },
      { decode_output_tokens: 14, decode_wall_ms: 2_500, completed_requests: 5, active_requests: 0 }
    ].each
    with_server(valid_sse) do
      result, = IQ3ChatCapture.execute(@config, raw_io: StringIO.new, clock: no_counter_clock,
        native_status_reader: -> { snapshots.next })
      assert_equal 1.0, result.dig(:native_throughput, :tokens_per_second)
      assert_equal true, result.dig(:native_throughput, :ttft_excluded)
      assert_equal 2, result.dig(:native_throughput, :output_tokens)
      assert_equal 100, result[:request_to_first_generated_output_ns]
      assert_equal 'native_status', result[:throughput_clock]
    end
  end

  def test_native_status_clock_rejects_concurrency_counter_reset_and_usage_mismatch
    before = { decode_output_tokens: 12, decode_wall_ms: 500, completed_requests: 4, active_requests: 0 }
    concurrent = before.merge(active_requests: 1)
    assert_match(/active requests/, assert_raises(IQ3ChatCapture::Error) {
      IQ3ChatCapture.native_throughput_summary(concurrent, before.merge(completed_requests: 5), 2)
    }.message)
    reset = before.merge(decode_output_tokens: 10, completed_requests: 5)
    assert_match(/moved backwards/, assert_raises(IQ3ChatCapture::Error) {
      IQ3ChatCapture.native_throughput_summary(before, reset, 2)
    }.message)
    mismatch = before.merge(decode_output_tokens: 15, completed_requests: 5, decode_wall_ms: 2_500)
    assert_match(/differs from response usage/, assert_raises(IQ3ChatCapture::Error) {
      IQ3ChatCapture.native_throughput_summary(before, mismatch, 2)
    }.message)
  end

  def test_native_status_reader_requires_complete_server_counters
    uri = URI('http://127.0.0.1:18765/v1/chat/completions')
    response = Struct.new(:code, :body).new('200', JSON.generate(
      metrics: { decode_output_tokens: 14, decode_wall_ms: 2_500 },
      requests: { completed: 5 }, http: { requests: { active: 0 } }
    ))
    fake_http = Object.new
    fake_http.define_singleton_method(:start) { |&block| block.call(self) }
    fake_http.define_singleton_method(:get) do |path|
      raise "unexpected status path #{path}" unless path == '/status'
      response
    end
    snapshot = IQ3ChatCapture.native_status_snapshot(uri, http_factory: ->(_uri) { fake_http })
    assert_equal({ decode_output_tokens: 14, decode_wall_ms: 2_500,
                   completed_requests: 5, active_requests: 0 }, snapshot)

    response.body = '{bad json'
    assert_match(/malformed native status/, assert_raises(IQ3ChatCapture::Error) {
      IQ3ChatCapture.native_status_snapshot(uri, http_factory: ->(_uri) { fake_http })
    }.message)
  end

  def test_campaign_identity_separates_sampled_and_no_counter_series
    sampled_config = @config
    no_counter_config = @config.merge(storage_device: 'none')
    sampled_identity = IQ3ChatCapture.campaign_identity(sampled_config)
    no_counter_identity = IQ3ChatCapture.campaign_identity(no_counter_config)
    refute_equal sampled_identity[:storage_mode], no_counter_identity[:storage_mode]
    refute_equal sampled_identity[:storage_device], no_counter_identity[:storage_device]

    sampled_entry = JSON.parse(JSON.generate(sampled_identity)).merge(
      'type' => 'capture', 'complete' => true, 'replicate_id' => 'sampled-rep'
    )
    File.write(@campaign, JSON.generate(sampled_entry) + "\n")
    IQ3ChatCapture.validate_campaign!(@campaign, no_counter_identity, 'control-rep')
    duplicate = assert_raises(IQ3ChatCapture::Error) do
      IQ3ChatCapture.validate_campaign!(@campaign, sampled_identity, 'sampled-rep')
    end
    assert_match(/duplicate replicate id/, duplicate.message)
    changed_device = IQ3ChatCapture.campaign_identity(@config.merge(storage_device: 'disk1'))
    drift = assert_raises(IQ3ChatCapture::Error) do
      IQ3ChatCapture.validate_campaign!(@campaign, changed_device, 'other-rep')
    end
    assert_match(/identity drift.*storage_device/, drift.message)
  end

  def test_rejects_missing_usage_chunk
    body = valid_sse(include_usage: false)
    assert_capture_error(body, /missing OpenAI usage chunk/)
  end

  def test_rejects_truncated_event_and_missing_done
    assert_capture_error(valid_sse.sub("data: [DONE]\n\n", ''), /missing \[DONE\]/)
    assert_capture_error(valid_sse.sub("data: [DONE]\n\n", 'data: {"open"'), /unterminated final event/)
  end

  def test_rejects_malformed_json_and_incomplete_finish
    malformed = "data: {not-json}\n\n" + usage_tail
    assert_capture_error(malformed, /malformed SSE JSON/)
    no_finish = role_and_content + chunk(choices: [], usage: { prompt_tokens: 9, completion_tokens: 2, total_tokens: 11 }) + "data: [DONE]\n\n"
    assert_capture_error(no_finish, /usage chunk must be final|finish_reason/)
  end

  def test_requires_finish_reason_before_usage_and_rejects_content_after_finish
    usage_first = role_and_content + chunk(choices: [], usage: { prompt_tokens: 9, completion_tokens: 2, total_tokens: 11 }) +
      chunk(choices: [{ index: 0, delta: {}, finish_reason: 'stop' }]) + "data: [DONE]\n\n"
    assert_capture_error(usage_first, /usage chunk must follow finish_reason/)
    trailing_content = role_and_content + chunk(choices: [{ index: 0, delta: {}, finish_reason: 'stop' }]) +
      content_event('late') + chunk(choices: [], usage: { prompt_tokens: 9, completion_tokens: 2, total_tokens: 11 }) + "data: [DONE]\n\n"
    assert_capture_error(trailing_content, /chunk arrived after finish_reason/)
  end

  def test_rejects_non_success_http_status
    with_server(valid_sse, status: 503) do
      error = assert_raises(IQ3ChatCapture::Error) { execute }
      assert_equal 503, error.status_code
      assert_match(/HTTP status 503/, error.message)
    end
  end

  def test_rejects_response_id_or_model_drift
    changed = valid_sse.sub('"id":"resp-1"', '"id":"resp-2"')
    assert_capture_error(changed, /response id drift/)
    changed_model = valid_sse.sub('"model":"fixture-model"', '"model":"other-model"')
    assert_capture_error(changed_model, /differs from requested/)
  end

  def test_rejects_inconsistent_usage_and_empty_or_missing_content
    bad_usage = valid_sse.sub('"total_tokens":11', '"total_tokens":12')
    assert_capture_error(bad_usage, /do not add up/)
    assert_capture_error(role_event + usage_tail, /stream ended without generated reasoning or visible content/)
  end

  def test_rejects_campaign_parameter_drift_and_duplicate_replicate_before_request
    first = valid_sse
    with_server(first) do |url|
      @config[:url] = url
      result, = execute
      IQ3ChatCapture.append_campaign(@campaign, result)
      @config[:url] = 'http://127.0.0.1:1/v1/chat/completions'
      @config[:max_tokens] = 33
      error = assert_raises(IQ3ChatCapture::Error) { execute }
      assert_match(/identity drift.*parameters/, error.message)
    end
  end

  def test_rejects_parameter_modes_that_do_not_match_frozen_protocol
    @config[:temperature] = 0.1
    @config[:url] = 'http://127.0.0.1:9/v1/chat/completions'
    error = assert_raises(IQ3ChatCapture::Error) { IQ3ChatCapture.validate_config!(@config) }
    assert_match(/greedy mode requires/, error.message)
  end

  def test_output_paths_must_be_distinct_and_new
    assert_equal true, IQ3ChatCapture.validate_output_paths!(@config)
    collision = @config.merge(campaign_path: @raw_path)
    assert_match(/must be distinct/, assert_raises(IQ3ChatCapture::Error) {
      IQ3ChatCapture.validate_output_paths!(collision)
    }.message)
    File.write(@receipt_path, 'occupied')
    assert_match(/output already exists/, assert_raises(IQ3ChatCapture::Error) {
      IQ3ChatCapture.validate_output_paths!(@config)
    }.message)
  end

  def test_storage_device_identity_change_rejects_capture
    reads = [storage_snapshot(100), storage_snapshot(110), storage_snapshot(140, registry_id: 8)].each
    error = nil
    with_server(valid_sse) do
      error = assert_raises(IQ3ChatCapture::Error) do
        IQ3ChatCapture.execute(@config, raw_io: StringIO.new, storage_reader: -> { reads.next }, clock: fixed_clock)
      end
    end
    assert_match(/storage counter identity changed/, error.message)
  end

  def test_campaign_rejects_bad_existing_rows_and_replicate_reuse
    File.write(@campaign, "{broken}\n")
    @config[:url] = 'http://127.0.0.1:1/'
    assert_match(/malformed JSON/, assert_raises(IQ3ChatCapture::Error) { execute }.message)
    File.write(@campaign, JSON.generate(JSON.parse(JSON.generate(IQ3ChatCapture.campaign_identity(@config))).merge(
      'type' => 'capture', 'complete' => true, 'replicate_id' => 'rep-01'
    )) + "\n")
    assert_match(/duplicate replicate id/, assert_raises(IQ3ChatCapture::Error) { execute }.message)
  end

  private

  def execute(storage_reader: nil, clock: fixed_clock)
    storage = [100, 110, 140, 150, 160].map { |bytes| storage_snapshot(bytes) }.each
    raw = StringIO.new
    storage_reader ||= -> { storage.next }
    result = IQ3ChatCapture.execute(@config, raw_io: raw, storage_reader: storage_reader, clock: clock)
    [result, raw.string]
  end

  def fixed_clock
    monotonic = [900, 950, 1_000, 1_100, 1_200, 1_300, 1_400, 1_500, 1_600, 1_700, 1_800, 1_900].each
    wall = (0..7).map { |i| "2026-11-01T00:00:0#{i}Z" }.each
    { mono: -> { monotonic.next }, wall: -> { wall.next } }
  end

  def no_counter_clock
    monotonic = [1_000, 1_100, 1_400, 1_500, 1_600].each
    wall = (0..4).map { |i| "2026-11-01T00:00:0#{i}Z" }.each
    { mono: -> { monotonic.next }, wall: -> { wall.next } }
  end

  def storage_snapshot(bytes, registry_id: 7)
    {
      device: 'disk0', media_name: 'Fixture SSD', device_tree_path: 'IODeviceTree:/StorageController',
      registry_id: registry_id, cumulative_read_bytes: bytes,
      source: 'IOKit IOBlockStorageDriver Statistics / Bytes (Read)', counter_unit: 'bytes',
      scope: 'system-wide selected whole physical-device block I/O; includes background and kernel activity',
      process_attribution: false, media_internal_traffic_attributed: false,
      timestamp_utc: '2026-11-01T00:00:00Z'
    }
  end

  def chunk(id: 'resp-1', model: 'fixture-model', choices:, usage: nil)
    value = { id: id, object: 'chat.completion.chunk', model: model, choices: choices }
    value[:usage] = usage if usage
    "data: #{JSON.generate(value)}\n\n"
  end

  def role_event
    chunk(choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: nil }])
  end

  def role_and_content
    role_event + reasoning_event('thinking prefix') + content_event('first') + content_event('second')
  end

  def reasoning_event(text)
    chunk(choices: [{ index: 0, delta: { reasoning_content: text }, finish_reason: nil }])
  end

  def content_event(text)
    chunk(choices: [{ index: 0, delta: { content: text }, finish_reason: nil }])
  end

  def usage_tail(include_usage: true)
    finish = chunk(choices: [{ index: 0, delta: {}, finish_reason: 'stop' }])
    usage = include_usage ? chunk(choices: [], usage: { prompt_tokens: 9, completion_tokens: 2, total_tokens: 11 }) : ''
    finish + usage + "data: [DONE]\n\n"
  end

  def valid_sse(include_usage: true)
    role_and_content + usage_tail(include_usage: include_usage)
  end

  def with_server(response_body, status: 200)
    @server = TCPServer.new('127.0.0.1', 0)
    port = @server.addr[1]
    server_thread = Thread.new do
      begin
        client = Timeout.timeout(1) { @server.accept }
      rescue Timeout::Error
        next
      end
      request_line = client.gets
      headers = {}
      while (line = client.gets) && line != "\r\n" && line != "\n"
        name, value = line.split(':', 2)
        headers[name.downcase] = value.to_s.strip
      end
      request_json = client.read(Integer(headers.fetch('content-length')))
      @server_request = JSON.parse(request_json)
      @request_line = request_line
      @response_headers = { 'content-type' => 'text/event-stream' }
      chunks = response_body.bytes.each_slice(13).map { |slice| slice.pack('C*') }
      reason = status == 200 ? 'OK' : 'Service Unavailable'
      client.write("HTTP/1.1 #{status} #{reason}\r\nContent-Type: text/event-stream\r\nContent-Length: #{response_body.bytesize}\r\nConnection: close\r\n\r\n")
      chunks.each { |part| client.write(part) }
      client.close
    rescue Errno::EPIPE, Errno::ECONNRESET
      client&.close
    ensure
      @server.close unless @server.closed?
    end
    @config[:url] = "http://127.0.0.1:#{port}/v1/chat/completions"
    yield @config[:url]
  ensure
    Timeout.timeout(2) { server_thread.join } if server_thread
    server_thread.value if server_thread
  end

  def assert_capture_error(body, pattern)
    with_server(body) do
      error = assert_raises(IQ3ChatCapture::Error) { execute }
      assert_match(pattern, error.message)
    end
  end
end
