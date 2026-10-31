#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'optparse'

module NativeTraceAnalyzer
  module_function

  def read_trace(path, counter)
    lines = File.readlines(path, chomp: true)
    raise "#{path}: empty trace" if lines.empty?
    records = lines.each_with_index.map do |line, i|
      begin
        JSON.parse(line)
      rescue JSON::ParserError => e
        raise "#{path}:#{i + 1}: malformed JSON: #{e.message}"
      end
    end
    raise "#{path}: missing begin record" unless records.first['type'] == 'begin' && records.first['version'] == 1
    raise "#{path}: missing end record (incomplete trace)" unless records.last['type'] == 'end'
    raise "#{path}: truncated trace cannot be analyzed" if records.any? { |r| r['type'] == 'truncated' } || records.last['truncated'] == true
    ending = records.pop
    records.shift
    raise "#{path}: invalid #{counter} count" unless ending[counter] == records.length
    raise "#{path}: dropped records in complete trace" unless ending['dropped'] == 0
    [records, ending]
  end

  def tokens(path)
    records, = read_trace(path, 'events')
    by_request = {}
    records.each do |r|
      type = r['type']
      raise "#{path}: unexpected record type #{type.inspect}" unless %w[tokens request_end].include?(type)
      id = r['request']
      raise "#{path}: invalid request id" unless id.is_a?(String) && id.match?(/\A\d+\z/)
      state = (by_request[id] ||= { ids: [], batches: [], ended: false })
      raise "#{path}: record after request_end for request #{id}" if state[:ended]
      if type == 'tokens'
        offset, time, ids = r.values_at('offset', 'time_ms', 'tokens')
        raise "#{path}: invalid token offset for request #{id}" unless offset.is_a?(Integer) && offset == state[:ids].length
        raise "#{path}: invalid token batch for request #{id}" unless ids.is_a?(Array) && !ids.empty? && ids.all? { |v| v.is_a?(Integer) && v >= 0 && v <= 0xffff_ffff }
        raise "#{path}: invalid token time for request #{id}" unless finite_nonnegative?(time)
        if state[:batches].any? && time < state[:batches].last[:time_ms]
          raise "#{path}: nonmonotonic token time for request #{id}"
        end
        state[:batches] << { offset: offset, size: ids.size, time_ms: time }
        state[:ids].concat(ids)
      else
        emitted, time = r.values_at('emitted', 'time_ms')
        raise "#{path}: invalid emitted count for request #{id}" unless emitted.is_a?(Integer) && emitted == state[:ids].length
        raise "#{path}: invalid request end time for request #{id}" unless finite_nonnegative?(time)
        if state[:batches].any? && time < state[:batches].last[:time_ms]
          raise "#{path}: nonmonotonic request end time for request #{id}"
        end
        state[:ended] = true
        state[:end_time_ms] = time
      end
    end
    by_request.each do |id, state|
      raise "#{path}: request #{id} has no request_end" unless state[:ended]
    end
    by_request
  end

  def finite_nonnegative?(n)
    n.is_a?(Numeric) && n.finite? && n >= 0
  end

  def cycle_report(path)
    records, = read_trace(path, 'cycles')
    raise "#{path}: unexpected non-cycle record" unless records.all? { |r| r['type'] == 'cycle' }
    records.map do |r|
      %w[command_wall_ns gpu_command_span_ns host_wait_ns verified retained accepted output].each do |key|
        raise "#{path}: cycle missing or invalid #{key}" unless r.key?(key)
      end
      %w[command_wall_ns gpu_command_span_ns host_wait_ns verified retained accepted].each do |key|
        raise "#{path}: invalid cycle #{key}" unless r[key].is_a?(Integer) && r[key] >= 0
      end
      raise "#{path}: invalid cycle output" unless r['output'].is_a?(Array) && !r['output'].empty? && r['output'].all? { |v| v.is_a?(Integer) && v >= 0 }
      { request: r['request'], cycle: r['cycle'], command_wall_ns: r['command_wall_ns'],
        gpu_command_span_ns: r['gpu_command_span_ns'], host_wait_ns: r['host_wait_ns'],
        verified: r['verified'], retained: r['retained'], accepted: r['accepted'], output_count: r['output'].length }
    end
  end

  def summary(state)
    n = state[:ids].length
    first = state[:batches].first
    last = state[:batches].last
    elapsed = first && last ? last[:time_ms] - first[:time_ms] : 0
    rate = if n > 1 && elapsed > 0
             (n - first[:size]) / (elapsed / 1000.0)
           end
    { token_count: n, token_ids: state[:ids], batch_count: state[:batches].length,
      first_batch_size: first ? first[:size] : 0, interval_ms: elapsed,
      tokens_per_second: rate, rate_unavailable_reason: (rate ? nil : (n <= 1 ? 'fewer than two tokens' : 'zero-length token interval')),
      termination: 'request_end', end_time_ms: state[:end_time_ms] }
  end

  def run(argv)
    options = {}
    parser = OptionParser.new do |o|
      o.banner = 'Usage: analyze_native_trace.rb --tokens TRACE [--compare-tokens TRACE] [--cycles TRACE]'
      o.on('--tokens PATH', 'Native token trace') { |v| options[:tokens] = v }
      o.on('--compare-tokens PATH', 'Compare exact token IDs against another token trace') { |v| options[:compare] = v }
      o.on('--cycles PATH', 'Native cycle trace') { |v| options[:cycles] = v }
    end
    parser.parse!(argv)
    raise parser.to_s unless options[:tokens] && argv.empty?
    requests = tokens(options[:tokens])
    report = { requests: requests.transform_values { |state| summary(state) } }
    if options[:compare]
      other = tokens(options[:compare])
      a = requests.values.map { |s| s[:ids] }
      b = other.values.map { |s| s[:ids] }
      raise 'token trace request counts differ' unless a.size == b.size
      raise 'token trace IDs differ' unless a == b
      report[:exact_id_match] = true
    end
    report[:cycles] = cycle_report(options[:cycles]) if options[:cycles]
    puts JSON.pretty_generate(report)
  end
end

if $PROGRAM_NAME == __FILE__
  begin
    NativeTraceAnalyzer.run(ARGV)
  rescue StandardError => e
    warn "analyze_native_trace: #{e.message}"
    exit 1
  end
end
