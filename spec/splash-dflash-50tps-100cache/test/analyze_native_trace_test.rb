# frozen_string_literal: true

require 'minitest/autorun'
require 'json'
require 'tempfile'
require_relative '../tools/analyze_native_trace'

class AnalyzeNativeTraceTest < Minitest::Test
  def write_trace(records, counter)
    f = Tempfile.new('native-trace')
    f.write(({ type: 'begin', version: 1 }.to_json) + "\n")
    records.each { |r| f.write(r.to_json + "\n") }
    f.write({ type: 'end', counter => records.length, dropped: 0, truncated: false }.to_json + "\n")
    f.flush
    f
  end

  def token_records(batches, end_count: nil)
    records = []
    offset = 0
    batches.each do |time, ids|
      records << { type: 'tokens', request: '42', offset: offset, time_ms: time, tokens: ids }
      offset += ids.length
    end
    records << { type: 'request_end', request: '42', emitted: end_count || offset, time_ms: (batches.last || [0])[0] }
    records
  end

  def test_zero_and_one_token_have_no_fabricated_rate
    [[[], 0], [[[0.0, [7]]], 1]].each do |batches, expected|
      f = write_trace(token_records(batches), 'events')
      state = NativeTraceAnalyzer.tokens(f.path).fetch('42')
      assert_equal expected, state[:ids].length
      assert_nil NativeTraceAnalyzer.summary(state)[:tokens_per_second]
    ensure
      f.close!
    end
  end

  def test_uneven_batches_use_first_batch_adjusted_numerator_and_ms_conversion
    f = write_trace(token_records([[100.0, [10, 11]], [150.0, [12]], [300.0, [13, 14, 15]]]), 'events')
    result = NativeTraceAnalyzer.summary(NativeTraceAnalyzer.tokens(f.path).fetch('42'))
    assert_equal [10, 11, 12, 13, 14, 15], result[:token_ids]
    assert_in_delta 20.0, result[:tokens_per_second], 1e-10 # (6 - 2) / 0.20 seconds
  ensure
    f.close!
  end

  def test_nonmonotonic_times_bad_offsets_and_end_count_are_rejected
    [token_records([[10.0, [1]], [9.0, [2]]]),
     token_records([[10.0, [1]], [20.0, [2]]]).tap { |r| r[1][:offset] = 3 },
     token_records([[10.0, [1]]], end_count: 2)].each do |records|
      f = write_trace(records, 'events')
      assert_raises(RuntimeError) { NativeTraceAnalyzer.tokens(f.path) }
    ensure
      f.close!
    end
  end

  def test_cancellation_is_valid_when_terminated_by_request_end
    f = write_trace(token_records([[10.0, [9]], [30.0, [10]]]), 'events')
    assert_equal 'request_end', NativeTraceAnalyzer.summary(NativeTraceAnalyzer.tokens(f.path).fetch('42'))[:termination]
  ensure
    f.close!
  end

  def test_incomplete_and_truncated_files_are_rejected
    f = Tempfile.new('incomplete')
    f.write("{\"type\":\"begin\",\"version\":1}\n")
    f.flush
    assert_match(/incomplete trace/, assert_raises(RuntimeError) { NativeTraceAnalyzer.tokens(f.path) }.message)
    f.close!
    t = write_trace([{ type: 'truncated', written_events: 0 }], 'events')
    assert_match(/truncated/, assert_raises(RuntimeError) { NativeTraceAnalyzer.tokens(t.path) }.message)
  ensure
    f.close! if f
    t.close! if t
  end

  def test_cycles_report_individual_overlapping_timings_without_adding
    row = { type: 'cycle', request: '42', cycle: 3, command_wall_ns: 100, gpu_command_span_ns: 80,
            host_wait_ns: 20, verified: 4, retained: 2, accepted: 1, output: [5, 6] }
    f = write_trace([row], 'cycles')
    cycle = NativeTraceAnalyzer.cycle_report(f.path).first
    assert_equal 100, cycle[:command_wall_ns]
    assert_equal 80, cycle[:gpu_command_span_ns]
    assert_equal 20, cycle[:host_wait_ns]
    refute cycle.key?(:total_ns)
  ensure
    f.close!
  end
end
