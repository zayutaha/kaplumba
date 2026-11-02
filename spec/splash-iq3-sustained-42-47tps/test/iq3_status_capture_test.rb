# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'socket'
require 'tmpdir'
require_relative '../tools/iq3_status_capture'
require_relative '../tools/iq3_status_window_audit'

class IQ3StatusCaptureTest < Minitest::Test
  class LocalStatusServer
    attr_reader :url

    def initialize(responses)
      @responses = responses.dup
      @last_response = [200, '{}']
      @mutex = Mutex.new
      @server = TCPServer.new('127.0.0.1', 0)
      @url = "http://127.0.0.1:#{@server.addr[1]}/status"
      @thread = Thread.new { serve }
    end

    def close
      @server.close unless @server.closed?
      @thread.join(1)
      @thread.kill if @thread.alive?
    end

    private

    def serve
      loop do
        client = @server.accept
        client.gets
        while (line = client.gets)
          break if line == "\r\n"
        end
        status, body = @mutex.synchronize do
          @last_response = @responses.shift if @responses.any?
          @last_response
        end
        reason = status == 200 ? 'OK' : 'Internal Server Error'
        client.write("HTTP/1.1 #{status} #{reason}\r\n")
        client.write("Content-Type: application/json\r\n")
        client.write("Content-Length: #{body.bytesize}\r\n")
        client.write("Connection: close\r\n\r\n")
        client.write(body)
        client.close
      rescue IOError, Errno::EBADF, Errno::EINVAL
        break
      end
    end
  end

  def status(tokens:, wall:, active: [], completed: 0)
    {
      'active_requests' => active,
      'requests' => { 'completed' => completed },
      'metrics' => {
        'decode_output_tokens' => tokens,
        'decode_wall_ms' => wall
      }
    }
  end

  def active(id: 71, generated: 0, phase: 'decoding')
    { 'id' => id, 'phase' => phase, 'generated_tokens' => generated }
  end

  def replies(statuses)
    statuses.map { |body| [200, JSON.generate(body)] }
  end

  def capture(responses, output: nil, interval_ms: 1)
    Dir.mktmpdir('iq3-status-capture') do |directory|
      output ||= File.join(directory, 'snapshots.jsonl')
      server = LocalStatusServer.new(responses)
      begin
        report = yield(server, output)
        return [report, File.read(output)]
      ensure
        server.close
      end
    end
  end

  def test_captures_native_request_deltas_at_each_exact_boundary
    snapshots = [status(tokens: 500, wall: 12_000), status(tokens: 500, wall: 12_000, active: [active])]
    (1..7).each do |boundary|
      count = boundary * 128
      snapshots << status(tokens: 500 + count, wall: 12_000 + count * 20,
                          active: [active(generated: count)])
    end
    snapshots << status(tokens: 1_524, wall: 32_480, completed: 1)

    audit_report = nil
    report, contents = capture(replies(snapshots)) do |server, output|
      capture_report = IQ3StatusCapture.capture(url: server.url, output: output,
                                                interval_ms: 1, timeout_seconds: 2)
      audit_report = IQ3StatusWindowAudit.audit(output)
      capture_report
    end
    rows = contents.lines.map { |line| JSON.parse(line) }
    assert_equal 71, report[:request_id]
    assert_equal 1024, report[:generated_tokens]
    assert_equal [0, 128, 256, 384, 512, 640, 768, 896, 1024],
                 rows.map { |row| row.fetch('decode_output_tokens') }
    assert_equal 20_480.0, rows.last.fetch('decode_wall_ms')
    assert_equal true, rows.last.fetch('complete')
    assert rows.all? { |row| row.fetch('source') == 'native_status' }
    assert rows.each_cons(2).all? { |left, right| right.fetch('sampled_monotonic_ns') > left.fetch('sampled_monotonic_ns') }
    assert_equal 50.0, audit_report.fetch(:full_run_tok_per_second)
    assert_equal true, audit_report.fetch(:floor_run_pass)
  end

  def test_ignores_duplicate_status_snapshots_without_duplicate_rows
    snapshots = [status(tokens: 0, wall: 0), status(tokens: 0, wall: 0, active: [active])]
    snapshots << status(tokens: 128, wall: 3_000, active: [active(generated: 128)])
    snapshots << status(tokens: 128, wall: 3_000, active: [active(generated: 128)])
    snapshots << status(tokens: 256, wall: 6_000, active: [active(generated: 256)])
    (3..7).each do |boundary|
      count = boundary * 128
      snapshots << status(tokens: count, wall: count * 24,
                          active: [active(generated: count)])
    end
    snapshots << status(tokens: 1024, wall: 24_000, completed: 1)

    _report, contents = capture(replies(snapshots)) do |server, output|
      IQ3StatusCapture.capture(url: server.url, output: output,
                               interval_ms: 1, timeout_seconds: 2)
    end
    tokens = contents.lines.map { |line| JSON.parse(line).fetch('decode_output_tokens') }
    assert_equal tokens.uniq, tokens
    assert_equal [0, 128, 256, 384, 512, 640, 768, 896, 1024], tokens
  end

  def test_uses_decode_metrics_when_prefill_has_already_sent_first_token
    base_tokens = 400
    base_wall = 8_000
    snapshots = [
      status(tokens: base_tokens, wall: base_wall),
      status(tokens: base_tokens, wall: base_wall,
             active: [active(generated: 1, phase: 'prefilling')]),
      status(tokens: base_tokens + 128, wall: base_wall + 2_560,
             active: [active(generated: 129)])
    ]
    (2..7).each do |boundary|
      count = boundary * 128
      snapshots << status(tokens: base_tokens + count, wall: base_wall + count * 20,
                          active: [active(generated: count + 1)])
    end
    snapshots << status(tokens: base_tokens + 1024, wall: base_wall + 20_480,
                        completed: 1)

    audit_report = nil
    _report, contents = capture(replies(snapshots)) do |server, output|
      result = IQ3StatusCapture.capture(url: server.url, output: output,
                                       interval_ms: 1, timeout_seconds: 2)
      audit_report = IQ3StatusWindowAudit.audit(output)
      result
    end
    rows = contents.lines.map { |line| JSON.parse(line) }
    assert_equal 1_024, rows.last.fetch('decode_output_tokens')
    assert_equal 20_480.0, rows.last.fetch('decode_wall_ms')
    assert_equal true, audit_report.fetch(:floor_run_pass)
  end

  def test_reports_a_skipped_boundary_and_marks_partial_capture
    snapshots = [status(tokens: 0, wall: 0), status(tokens: 0, wall: 0, active: [active]),
                 status(tokens: 130, wall: 2_000, active: [active(generated: 130)])]
    Dir.mktmpdir('iq3-status-capture') do |directory|
      output = File.join(directory, 'partial.jsonl')
      server = LocalStatusServer.new(replies(snapshots))
      error = assert_raises(IQ3StatusCapture::CaptureError) do
        IQ3StatusCapture.capture(url: server.url, output: output,
                                 interval_ms: 1, timeout_seconds: 2)
      end
      server.close
      assert_match(/missed 128-token boundary: expected 128, observed 130/, error.message)
      assert_equal true, JSON.parse(File.read(output).lines.last).fetch('truncated')
    end
  end

  def test_rejects_request_identity_changes
    snapshots = [status(tokens: 0, wall: 0), status(tokens: 0, wall: 0, active: [active]),
                 status(tokens: 128, wall: 3_000, active: [active(id: 72, generated: 128)])]
    assert_capture_error(replies(snapshots), /active request id changed/)
  end

  def test_rejects_counter_resets
    snapshots = [status(tokens: 20, wall: 500), status(tokens: 19, wall: 499)]
    assert_capture_error(replies(snapshots), /counter reset/)
  end

  def test_rejects_multiple_active_requests
    snapshots = [status(tokens: 0, wall: 0), status(tokens: 0, wall: 0,
                 active: [active, active(id: 72)])]
    assert_capture_error(replies(snapshots), /one active request/)
  end

  def test_rejects_malformed_active_request_identity
    snapshots = [status(tokens: 0, wall: 0),
                 status(tokens: 0, wall: 0, active: [{ 'id' => '71' }])]
    assert_capture_error(replies(snapshots), /positive integer id/)
  end

  def test_rejects_request_that_completes_between_idle_polls
    snapshots = [status(tokens: 0, wall: 0, completed: 2),
                 status(tokens: 128, wall: 3_000, completed: 3)]
    assert_capture_error(replies(snapshots), /completed between polls/)
  end

  def test_rejects_missing_native_decode_metrics
    malformed = status(tokens: 0, wall: 0)
    malformed['metrics'].delete('decode_output_tokens')
    assert_capture_error(replies([malformed]), /decode_output_tokens must be a non-negative integer/)
  end

  def test_rejects_http_errors_and_malformed_json
    assert_capture_error([[503, 'busy']], /HTTP 503/)
    assert_capture_error([[200, '{']], /malformed JSON/)
  end

  def test_active_generated_tokens_are_not_used_as_the_decode_clock
    snapshots = [status(tokens: 0, wall: 0),
                 status(tokens: 0, wall: 0, active: [{ 'id' => 71 }]),
                 status(tokens: 128, wall: 3_000,
                        active: [{ 'id' => 71, 'generated_tokens' => 'prefill-first-token' }])]
    (2..7).each do |boundary|
      count = boundary * 128
      snapshots << status(tokens: count, wall: count * 24,
                          active: [{ 'id' => 71, 'generated_tokens' => -999 }])
    end
    snapshots << status(tokens: 1024, wall: 24_576, completed: 1)

    _report, contents = capture(replies(snapshots)) do |server, output|
      IQ3StatusCapture.capture(url: server.url, output: output,
                               interval_ms: 1, timeout_seconds: 2)
    end
    rows = contents.lines.map { |line| JSON.parse(line) }
    assert_equal [0, 128, 256, 384, 512, 640, 768, 896, 1024],
                 rows.map { |row| row.fetch('decode_output_tokens') }
  end

  def test_rejects_completed_counter_reset
    snapshots = [status(tokens: 10, wall: 100, completed: 5),
                 status(tokens: 10, wall: 100, completed: 0)]
    assert_capture_error(replies(snapshots), /requests\.completed counter reset/)
  end

  def test_rejects_non_status_endpoint
    Dir.mktmpdir('iq3-status-capture') do |directory|
      error = assert_raises(IQ3StatusCapture::CaptureError) do
        IQ3StatusCapture.capture(url: 'http://127.0.0.1:8888/events',
                                 output: File.join(directory, 'snapshots.jsonl'))
      end
      assert_match(/native \/status endpoint/, error.message)
    end
  end

  def test_rejects_output_overwrite
    Dir.mktmpdir('iq3-status-capture') do |directory|
      output = File.join(directory, 'existing.jsonl')
      File.write(output, 'keep')
      server = LocalStatusServer.new(replies([status(tokens: 0, wall: 0),
                                               status(tokens: 0, wall: 0, active: [active])]))
      error = assert_raises(IQ3StatusCapture::CaptureError) do
        IQ3StatusCapture.capture(url: server.url, output: output,
                                 interval_ms: 1, timeout_seconds: 2)
      end
      server.close
      assert_match(/output already exists/, error.message)
      assert_equal 'keep', File.read(output)
    end
  end

  def test_does_not_attempt_partial_write_if_destination_appears_mid_capture
    Dir.mktmpdir('iq3-status-capture') do |directory|
      output = File.join(directory, 'appeared.jsonl')
      replies = [status(tokens: 0, wall: 0),
                 status(tokens: 0, wall: 0, active: [active]),
                 status(tokens: 0, wall: 0, active: [active, active(id: 72)])]
      index = 0
      http_get = lambda do |_uri|
        current = replies.fetch(index)
        index += 1
        File.write(output, 'owned by another writer') if index == 2
        JSON.generate(current)
      end
      error = assert_raises(IQ3StatusCapture::CaptureError) do
        IQ3StatusCapture.capture(url: 'http://127.0.0.1/status', output: output,
                                 http_get: http_get, interval_ms: 1,
                                 timeout_seconds: 1)
      end
      assert_match(/one active request/, error.message)
      assert_equal 'owned by another writer', File.read(output)
    end
  end

  private

  def assert_capture_error(responses, pattern)
    Dir.mktmpdir('iq3-status-capture') do |directory|
      server = LocalStatusServer.new(responses)
      output = File.join(directory, 'snapshots.jsonl')
      error = assert_raises(IQ3StatusCapture::CaptureError) do
        IQ3StatusCapture.capture(url: server.url, output: output,
                                 interval_ms: 1, timeout_seconds: 1)
      end
      assert_match(pattern, error.message)
      server.close
    end
  end
end
