# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'tmpdir'
require_relative '../tools/iq3_status_window_audit'

class IQ3StatusWindowAuditTest < Minitest::Test
  TOOL = File.expand_path('../tools/iq3_status_window_audit.rb', __dir__)

  def snapshots(interval_ms: Array.new(8, 3000), request_id: 17)
    rows = [{
      'request_id' => request_id,
      'source' => 'native_status',
      'decode_output_tokens' => 0,
      'decode_wall_ms' => 0
    }]
    tokens = 0
    wall = 0
    interval_ms.each do |elapsed|
      tokens += 128
      wall += elapsed
      rows << {
        'request_id' => request_id,
        'source' => 'native_status',
        'decode_output_tokens' => tokens,
        'decode_wall_ms' => wall
      }
    end
    rows.last['complete'] = true
    rows
  end

  def write_jsonl(path, rows)
    File.open(path, 'wb') { |file| rows.each { |row| file.write(JSON.generate(row) + "\n") } }
    path
  end

  def assert_invalid(path, fragment)
    error = assert_raises(IQ3StatusWindowAudit::InvalidRun) { IQ3StatusWindowAudit.audit(path) }
    assert_includes error.message, fragment
  end

  def test_reports_exact_256_token_windows_with_50_percent_overlap
    Dir.mktmpdir do |dir|
      path = write_jsonl(File.join(dir, 'status.jsonl'), snapshots)
      report = IQ3StatusWindowAudit.audit(path)
      assert_equal 17, report[:request_id]
      assert_equal 1024, report[:generated_tokens]
      assert_equal 7, report[:rolling_window_count]
      assert_equal [0, 128, 256, 384, 512, 640, 768], report[:rolling_windows].map { |w| w[:start_tokens] }
      assert_equal [256, 384, 512, 640, 768, 896, 1024], report[:rolling_windows].map { |w| w[:end_tokens] }
      assert_in_delta 42.6667, report[:full_run_tok_per_second], 0.001
      assert_in_delta 42.6667, report[:median_window_tok_per_second], 0.001
      assert_equal 1.0, report[:min_window_to_median_ratio]
      assert_equal 1.0, report[:last_to_first_window_ratio]
      assert report[:floor_run_pass]
      refute report[:target_run_pass]
    end
  end

  def test_rejects_short_run_and_missing_completion_marker
    Dir.mktmpdir do |dir|
      short = snapshots(interval_ms: Array.new(7, 3000))
      assert_invalid(write_jsonl(File.join(dir, 'short.jsonl'), short), 'at least 1024')

      incomplete = snapshots
      incomplete.last.delete('complete')
      assert_invalid(write_jsonl(File.join(dir, 'incomplete.jsonl'), incomplete), 'complete:true')
    end
  end

  def test_rejects_missing_or_inexact_128_token_boundaries
    Dir.mktmpdir do |dir|
      missing = snapshots
      missing.delete_at(3)
      assert_invalid(write_jsonl(File.join(dir, 'missing.jsonl'), missing), 'missing 128-token boundary')

      inexact = snapshots
      inexact[2]['decode_output_tokens'] = 257
      assert_invalid(write_jsonl(File.join(dir, 'inexact.jsonl'), inexact), 'multiple of 128')
    end
  end

  def test_rejects_wrong_source_request_and_invalid_counters
    Dir.mktmpdir do |dir|
      cases = {
        'source.jsonl' => ->(rows) { rows[2]['source'] = 'sse' },
        'request.jsonl' => ->(rows) { rows[2]['request_id'] = 18 },
        'nonpositive-request.jsonl' => ->(rows) { rows[0]['request_id'] = 0 },
        'regression.jsonl' => ->(rows) { rows[3]['decode_wall_ms'] = rows[2]['decode_wall_ms'] },
        'negative.jsonl' => ->(rows) { rows[2]['decode_wall_ms'] = -1 },
        'truncated.jsonl' => ->(rows) { rows[3]['truncated'] = true }
      }
      cases.each do |name, mutate|
        rows = snapshots
        mutate.call(rows)
        assert_invalid(write_jsonl(File.join(dir, name), rows),
                       name == 'source.jsonl' ? 'source must be native_status' :
                       name == 'request.jsonl' ? 'same positive integer' :
                       name == 'nonpositive-request.jsonl' ? 'positive integer' :
                       name == 'regression.jsonl' ? 'must increase' :
                       name == 'negative.jsonl' ? 'finite non-negative' : 'truncated capture')
      end
    end
  end

  def test_reports_low_rate_and_window_stability_failures
    Dir.mktmpdir do |dir|
      slow = write_jsonl(File.join(dir, 'slow.jsonl'), snapshots(interval_ms: Array.new(8, 3200)))
      slow_report = IQ3StatusWindowAudit.audit(slow)
      assert_operator slow_report[:full_run_tok_per_second], :<, IQ3StatusWindowAudit::FLOOR_RUN_TPS
      refute slow_report[:floor_run_pass]
      refute slow_report[:target_run_pass]

      uneven_intervals = Array.new(8, 2400)
      uneven_intervals[3] = 6000
      uneven = write_jsonl(File.join(dir, 'uneven.jsonl'), snapshots(interval_ms: uneven_intervals))
      uneven_report = IQ3StatusWindowAudit.audit(uneven)
      assert_operator uneven_report[:full_run_tok_per_second], :>, IQ3StatusWindowAudit::FLOOR_RUN_TPS
      assert_operator uneven_report[:min_window_to_median_ratio], :<, IQ3StatusWindowAudit::MIN_WINDOW_RATIO
      refute uneven_report[:stability_pass]
      refute uneven_report[:floor_run_pass]
    end
  end


  def test_accepts_a_stable_run_above_the_47_per_run_threshold
    Dir.mktmpdir do |dir|
      path = write_jsonl(File.join(dir, 'fast.jsonl'), snapshots(interval_ms: Array.new(8, 2700)))
      report = IQ3StatusWindowAudit.audit(path)
      assert_operator report[:full_run_tok_per_second], :>, 47.0
      assert report[:floor_run_pass]
      assert report[:target_run_pass]
      assert report[:stability_pass]
    end
  end

  def test_rejects_late_run_degradation_even_when_minimum_window_ratio_passes
    Dir.mktmpdir do |dir|
      intervals = [2700, 2700, 2750, 2750, 2800, 2800, 2850, 2850]
      path = write_jsonl(File.join(dir, 'late-decline.jsonl'), snapshots(interval_ms: intervals))
      report = IQ3StatusWindowAudit.audit(path)
      assert_operator report[:full_run_tok_per_second], :>, IQ3StatusWindowAudit::FLOOR_RUN_TPS
      assert_operator report[:min_window_to_median_ratio], :>=, IQ3StatusWindowAudit::MIN_WINDOW_RATIO
      assert_operator report[:last_to_first_window_ratio], :<, IQ3StatusWindowAudit::MIN_LAST_FIRST_RATIO
      refute report[:stability_pass]
      refute report[:floor_run_pass]
    end
  end

  def test_cli_exits_nonzero_for_floor_failure_and_emits_report
    Dir.mktmpdir do |dir|
      good = write_jsonl(File.join(dir, 'good.jsonl'), snapshots)
      stdout, stderr, status = Open3.capture3(RbConfig.ruby, TOOL, good)
      assert status.success?, stderr
      assert_equal 7, JSON.parse(stdout).fetch('rolling_window_count')

      low = write_jsonl(File.join(dir, 'low.jsonl'), snapshots(interval_ms: Array.new(8, 3200)))
      _stdout, _stderr, status = Open3.capture3(RbConfig.ruby, TOOL, low)
      assert_equal 1, status.exitstatus
    end
  end
end
