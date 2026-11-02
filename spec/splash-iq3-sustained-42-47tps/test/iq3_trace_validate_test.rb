# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'tmpdir'
require 'zlib'
require_relative '../tools/iq3_trace_validate'

class IQ3TraceValidateTest < Minitest::Test
  TOOL = File.expand_path('../tools/iq3_trace_validate.rb', __dir__)
  REPO = File.expand_path('../../..', __dir__)
  REAL_TRACE_DIR = File.join(REPO, 'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128')

  def write_trace(path, rows, gzip: false)
    File.open(path, 'wb') do |raw|
      if gzip
        writer = Zlib::GzipWriter.new(raw)
        rows.each { |row| writer.write(JSON.generate(row) + "\n") }
        writer.close
      else
        rows.each { |row| raw.write(JSON.generate(row) + "\n") }
      end
    end
    path
  end

  def valid_trace(counter: 'events', rows: nil, limit: 4096, end_fields: {})
    rows ||= [{ 'type' => 'event', 'n' => 1 }, { 'type' => 'request_end', 'n' => 2 }]
    [{ 'type' => 'begin', 'version' => 1, 'pid' => 1, 'limit_bytes' => limit }] + rows +
      [{ 'type' => 'end', counter => rows.length, 'dropped' => 0, 'truncated' => false }.merge(end_fields)]
  end

  def test_valid_plain_and_gzip_traces_report_uncompressed_bytes
    Dir.mktmpdir do |dir|
      rows = valid_trace
      plain = write_trace(File.join(dir, 'trace.jsonl'), rows)
      gzip = write_trace(File.join(dir, 'trace.jsonl.gz'), rows, gzip: true)
      [plain, gzip].each do |path|
        result = IQ3TraceValidate.validate(path)
        assert_equal 2, result.records
        assert_equal 'events', result.count_field
        assert_equal 4096, result.limit_bytes
        assert_equal File.size(path), result.bytes if path == plain
        assert_operator result.bytes, :>, File.size(path) if path == gzip
      end
    end
  end

  def test_accepts_real_splash_trace_schemas
    cases = {
      'decode.jsonl' => ['cycles', 53],
      'tokens.jsonl' => ['events', 53],
      'moe-routes.jsonl.gz' => ['routes', 23_760],
      'slot-events.jsonl.gz' => ['events', 1_719_897]
    }
    cases.each do |name, (field, count)|
      result = IQ3TraceValidate.validate(File.join(REAL_TRACE_DIR, name))
      assert_equal field, result.count_field, name
      assert_equal count, result.records, name
    end
  end

  def test_rejects_empty_malformed_and_marker_errors
    Dir.mktmpdir do |dir|
      empty = File.join(dir, 'empty.jsonl')
      File.write(empty, '')
      assert_invalid(empty, 'empty')

      malformed = File.join(dir, 'malformed.jsonl')
      File.write(malformed, "{bad json}\n")
      assert_invalid(malformed, 'invalid JSON')

      no_begin = File.join(dir, 'no-begin.jsonl')
      write_trace(no_begin, [{ 'type' => 'event' }, { 'type' => 'end', 'events' => 1, 'truncated' => false }])
      assert_invalid(no_begin, 'first record must be a begin marker')

      no_end = File.join(dir, 'no-end.jsonl')
      write_trace(no_end, [{ 'type' => 'begin', 'limit_bytes' => 4096 }, { 'type' => 'event' }])
      assert_invalid(no_end, 'no end marker')

      after_end = File.join(dir, 'after-end.jsonl')
      write_trace(after_end, valid_trace + [{ 'type' => 'event', 'n' => 3 }])
      assert_invalid(after_end, 'record appears after end marker')
    end
  end

  def test_rejects_bad_limit_count_drop_and_truncation
    Dir.mktmpdir do |dir|
      invalid_limits = [1023, IQ3TraceValidate::MAX_LIMIT_BYTES + 1, '4096', nil]
      invalid_limits.each_with_index do |limit, index|
        path = File.join(dir, "limit-#{index}.jsonl")
        rows = valid_trace
        rows[0]['limit_bytes'] = limit
        write_trace(path, rows)
        assert_invalid(path, 'limit_bytes')
      end

      wrong_count = File.join(dir, 'wrong-count.jsonl')
      rows = valid_trace
      rows.last['events'] = 1
      write_trace(wrong_count, rows)
      assert_invalid(wrong_count, 'found 2 data records')

      dropped = File.join(dir, 'dropped.jsonl')
      write_trace(dropped, valid_trace(end_fields: { 'dropped' => 1 }))
      assert_invalid(dropped, 'dropped records')

      truncated = File.join(dir, 'truncated.jsonl')
      write_trace(truncated, valid_trace(end_fields: { 'truncated' => true }))
      assert_invalid(truncated, 'marked truncated')

      marker = File.join(dir, 'truncation-marker.jsonl')
      rows = valid_trace
      rows.insert(rows.length - 1, { 'type' => 'truncated', 'written_events' => 2 })
      rows.last['events'] = 2
      write_trace(marker, rows)
      assert_invalid(marker, 'truncation marker')
    end
  end

  def test_rejects_actual_bytes_over_limit_and_conflicting_count_fields
    Dir.mktmpdir do |dir|
      oversize = File.join(dir, 'oversize.jsonl')
      write_trace(oversize, valid_trace(limit: 1024, rows: [{ 'type' => 'event', 'data' => 'x' * 1100 }]))
      assert_invalid(oversize, 'bytes exceed configured limit')

      conflicting = File.join(dir, 'conflicting.jsonl')
      rows = valid_trace
      rows.last['cycles'] = 2
      write_trace(conflicting, rows)
      assert_invalid(conflicting, 'exactly one count field')
    end
  end

  def test_cli_checks_each_file_and_returns_failure_for_bad_input
    Dir.mktmpdir do |dir|
      good = write_trace(File.join(dir, 'good.jsonl'), valid_trace)
      bad = File.join(dir, 'bad.jsonl')
      File.write(bad, "{}\n")
      stdout, stderr, status = Open3.capture3(RbConfig.ruby, TOOL, good, bad)
      refute status.success?
      assert_equal 1, stdout.lines.length
      assert_includes JSON.parse(stdout.lines.first), 'status'
      assert_includes stderr, 'first record must be a begin marker'
    end
  end

  def test_requires_at_least_one_path
    error = assert_raises(IQ3TraceValidate::InvalidTrace) do
      IQ3TraceValidate.validate_many([])
    end
    assert_includes error.message, 'at least one'
  end

  private

  def assert_invalid(path, message)
    error = assert_raises(IQ3TraceValidate::InvalidTrace) { IQ3TraceValidate.validate(path) }
    assert_includes error.message, message
  end
end
