#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'zlib'

# Validates one JSONL trace written by Splash's BoundedTrace or ExpertSlotTrace.
# It streams input so large slot traces do not need to be loaded into memory.
module IQ3TraceValidate
  MAX_LIMIT_BYTES = 4 * 1024 * 1024 * 1024
  COUNT_FIELDS = %w[cycles routes predictions events].freeze
  Result = Struct.new(:path, :records, :count_field, :bytes, :limit_bytes, keyword_init: true)

  class InvalidTrace < StandardError; end

  module_function

  def validate(path)
    limit = nil
    logical_bytes = 0
    data_records = 0
    begin_record = nil
    end_record = nil
    line_number = 0

    with_input(path) do |input|
      input.each_line do |line|
        line_number += 1
        logical_bytes += line.bytesize
        fail_trace(path, line_number, 'bytes exceed configured limit') if limit && logical_bytes > limit

        row = begin
          JSON.parse(line)
        rescue JSON::ParserError => e
          fail_trace(path, line_number, "invalid JSON: #{e.message}")
        end
        fail_trace(path, line_number, 'record must be a JSON object') unless row.is_a?(Hash)

        if line_number == 1
          begin_record = row
          fail_trace(path, line_number, 'first record must be a begin marker') unless row['type'] == 'begin'
          limit = row['limit_bytes']
          unless limit.is_a?(Integer) && limit >= 1024 && limit <= MAX_LIMIT_BYTES
            fail_trace(path, line_number, "limit_bytes must be an integer from 1024 to #{MAX_LIMIT_BYTES}")
          end
          next
        end

        fail_trace(path, line_number, 'record appears after end marker') if end_record
        case row['type']
        when 'end'
          end_record = row
        when 'begin'
          fail_trace(path, line_number, 'duplicate begin marker')
        when 'truncated'
          fail_trace(path, line_number, 'trace contains a truncation marker')
        else
          data_records += 1
        end
      end
    end

    fail_trace(path, nil, 'trace is empty') unless begin_record
    fail_trace(path, nil, 'trace has no end marker') unless end_record
    fail_trace(path, nil, 'end marker must include a boolean truncated field') unless [true, false].include?(end_record['truncated'])
    fail_trace(path, nil, 'trace is marked truncated') if end_record['truncated']

    dropped = end_record.fetch('dropped', 0)
    unless dropped.is_a?(Integer) && dropped >= 0
      fail_trace(path, nil, 'dropped must be a non-negative integer')
    end
    fail_trace(path, nil, "trace reports #{dropped} dropped records") unless dropped.zero?

    fields = COUNT_FIELDS.select { |field| end_record.key?(field) }
    fail_trace(path, nil, "end marker must contain exactly one count field (#{COUNT_FIELDS.join(', ')})") unless fields.length == 1
    count_field = fields.first
    reported = end_record[count_field]
    unless reported.is_a?(Integer) && reported >= 0
      fail_trace(path, nil, "#{count_field} must be a non-negative integer")
    end
    fail_trace(path, nil, "#{count_field}=#{reported} but found #{data_records} data records") unless reported == data_records

    Result.new(path: path, records: data_records, count_field: count_field,
               bytes: logical_bytes, limit_bytes: limit)
  rescue Zlib::Error, IOError, SystemCallError => e
    raise InvalidTrace, "#{path}: #{e.class}: #{e.message}"
  end

  def validate_many(paths)
    raise InvalidTrace, 'provide at least one trace path' if paths.empty?

    paths.map { |path| validate(path) }
  end

  def with_input(path)
    if path.to_s.end_with?('.gz')
      Zlib::GzipReader.open(path) { |gzip| yield gzip }
    else
      File.open(path, 'rb') { |file| yield file }
    end
  end
  private_class_method :with_input

  def fail_trace(path, line, message)
    location = line ? "#{path}:#{line}" : path.to_s
    raise InvalidTrace, "#{location}: #{message}"
  end
  private_class_method :fail_trace
end

if $PROGRAM_NAME == __FILE__
  if ARGV.empty? || ARGV.include?('--help')
    warn "Usage: ruby #{File.basename(__FILE__)} TRACE.jsonl[.gz] [TRACE.jsonl[.gz] ...]"
    exit(ARGV.empty? ? 2 : 0)
  end

  failed = false
  ARGV.each do |path|
    begin
      result = IQ3TraceValidate.validate(path)
      puts JSON.generate(path: result.path, status: 'complete', records: result.records,
                         count_field: result.count_field, uncompressed_bytes: result.bytes,
                         limit_bytes: result.limit_bytes)
    rescue IQ3TraceValidate::InvalidTrace => e
      warn e.message
      failed = true
    end
  end
  exit(failed ? 1 : 0)
end
