#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'

# Audits one request's native /status snapshots. The collector writes one JSON
# object per exact 128-token boundary, including a zero baseline and a final
# snapshot marked complete:true. Example:
# {"request_id":7,"source":"native_status","decode_output_tokens":0,"decode_wall_ms":0}
# ...
# {"request_id":7,"source":"native_status","decode_output_tokens":1024,"decode_wall_ms":24000,"complete":true}
module IQ3StatusWindowAudit
  SAMPLE_TOKENS = 128
  WINDOW_TOKENS = 256
  MIN_TOKENS = 1024
  FLOOR_RUN_TPS = 41.5
  TARGET_RUN_TPS = 46.0
  MIN_WINDOW_RATIO = 0.90
  MIN_LAST_FIRST_RATIO = 0.95

  class InvalidRun < StandardError; end

  module_function

  def audit(path)
    rows = read_rows(path)
    validate_rows!(rows, path)

    by_tokens = rows.to_h { |row| [row.fetch('decode_output_tokens'), row] }
    total_tokens = rows.last.fetch('decode_output_tokens')
    total_ms = rows.last.fetch('decode_wall_ms') - rows.first.fetch('decode_wall_ms')
    overall_tps = total_tokens * 1000.0 / total_ms

    windows = (0..(total_tokens - WINDOW_TOKENS)).step(SAMPLE_TOKENS).map do |start_tokens|
      start_row = by_tokens.fetch(start_tokens)
      end_row = by_tokens.fetch(start_tokens + WINDOW_TOKENS)
      elapsed_ms = end_row.fetch('decode_wall_ms') - start_row.fetch('decode_wall_ms')
      {
        start_tokens: start_tokens,
        end_tokens: start_tokens + WINDOW_TOKENS,
        elapsed_ms: elapsed_ms,
        tok_per_second: WINDOW_TOKENS * 1000.0 / elapsed_ms
      }
    end

    rates = windows.map { |window| window.fetch(:tok_per_second) }.sort
    median_window_tps = median(rates)
    min_window_ratio = rates.first / median_window_tps
    last_first_ratio = windows.last.fetch(:tok_per_second) / windows.first.fetch(:tok_per_second)
    stable = min_window_ratio >= MIN_WINDOW_RATIO && last_first_ratio >= MIN_LAST_FIRST_RATIO

    {
      path: path,
      request_id: rows.first.fetch('request_id'),
      source: 'native_status',
      generated_tokens: total_tokens,
      decode_wall_ms: total_ms,
      full_run_tok_per_second: overall_tps,
      rolling_window_tokens: WINDOW_TOKENS,
      rolling_step_tokens: SAMPLE_TOKENS,
      rolling_window_count: windows.length,
      rolling_windows: windows,
      median_window_tok_per_second: median_window_tps,
      min_window_to_median_ratio: min_window_ratio,
      last_to_first_window_ratio: last_first_ratio,
      stability_pass: stable,
      floor_run_pass: overall_tps >= FLOOR_RUN_TPS && stable,
      target_run_pass: overall_tps >= TARGET_RUN_TPS && stable
    }
  end

  def read_rows(path)
    rows = []
    File.foreach(path).with_index(1) do |line, line_number|
      next if line.strip.empty?

      row = begin
        JSON.parse(line)
      rescue JSON::ParserError => e
        invalid(path, line_number, "invalid JSON: #{e.message}")
      end
      invalid(path, line_number, 'snapshot must be a JSON object') unless row.is_a?(Hash)
      rows << row
    end
    invalid(path, nil, 'no snapshots') if rows.empty?
    rows
  rescue SystemCallError, IOError => e
    raise InvalidRun, "#{path}: #{e.class}: #{e.message}"
  end
  private_class_method :read_rows

  def validate_rows!(rows, path)
    first = rows.first
    request_id = first['request_id']
    invalid(path, 1, 'request_id must be a positive integer') unless request_id.is_a?(Integer) && request_id.positive?
    invalid(path, 1, 'source must be native_status') unless first['source'] == 'native_status'
    invalid(path, 1, 'first snapshot must be the zero request-delta baseline') unless
      first['decode_output_tokens'] == 0 && first['decode_wall_ms'] == 0

    rows.each_with_index do |row, index|
      line = index + 1
      invalid(path, line, 'request_id must be the same positive integer') unless row['request_id'] == request_id
      invalid(path, line, 'source must be native_status') unless row['source'] == 'native_status'
      tokens = row['decode_output_tokens']
      unless tokens.is_a?(Integer) && tokens >= 0 && (tokens % SAMPLE_TOKENS).zero?
        invalid(path, line, "decode_output_tokens must be a non-negative multiple of #{SAMPLE_TOKENS}")
      end
      wall = row['decode_wall_ms']
      unless wall.is_a?(Numeric) && wall.finite? && wall >= 0
        invalid(path, line, 'decode_wall_ms must be a finite non-negative number')
      end
      invalid(path, line, 'truncated capture is not accepted') if row['truncated'] == true
      if row['complete'] == true && index != rows.length - 1
        invalid(path, line, 'snapshot appears after complete marker')
      end
      if index.positive?
        previous = rows[index - 1]
        expected = previous['decode_output_tokens'] + SAMPLE_TOKENS
        invalid(path, line, "missing 128-token boundary: expected #{expected}") unless tokens == expected
        invalid(path, line, 'decode_wall_ms must increase with generated tokens') unless wall > previous['decode_wall_ms']
      end
    end

    last = rows.last
    invalid(path, rows.length, 'final snapshot must have complete:true (capture may be truncated)') unless last['complete'] == true
    invalid(path, rows.length, "at least #{MIN_TOKENS} generated tokens are required") unless
      last['decode_output_tokens'] >= MIN_TOKENS
  end
  private_class_method :validate_rows!

  def median(sorted_values)
    middle = sorted_values.length / 2
    return sorted_values[middle] if sorted_values.length.odd?

    (sorted_values[middle - 1] + sorted_values[middle]) / 2.0
  end
  private_class_method :median

  def invalid(path, line, message)
    location = line ? "#{path}:#{line}" : path.to_s
    raise InvalidRun, "#{location}: #{message}"
  end
  private_class_method :invalid
end

if $PROGRAM_NAME == __FILE__
  if ARGV.length != 1 || ARGV.include?('--help')
    warn "Usage: ruby #{File.basename(__FILE__)} NATIVE_STATUS_SNAPSHOTS.jsonl"
    warn 'Each record must be a native_status request-delta snapshot at an exact 128-token boundary; final record requires complete:true.'
    exit(ARGV.include?('--help') ? 0 : 2)
  end

  begin
    report = IQ3StatusWindowAudit.audit(ARGV.fetch(0))
    puts JSON.pretty_generate(report)
    exit(report.fetch(:floor_run_pass) ? 0 : 1)
  rescue IQ3StatusWindowAudit::InvalidRun => e
    warn e.message
    exit 2
  end
end
