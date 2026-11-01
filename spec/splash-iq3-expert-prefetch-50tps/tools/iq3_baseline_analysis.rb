#!/usr/bin/env ruby
# frozen_string_literal: true

# Offline analysis for complete Splash native traces. See --help for the JSON
# manifest schema and the exact timing and I/O attribution boundaries.
require 'json'
require 'optparse'

module IQ3BaselineAnalysis
  module_function

  UINT32_MAX = 0xffff_ffff
  LOGICAL_IO_KEYS = %w[demand_read_bytes speculative_read_bytes].freeze

  def finite_nonnegative?(value)
    value.is_a?(Numeric) && value.finite? && value >= 0
  end

  def read_trace(path, counter)
    records = File.readlines(path, chomp: true).each_with_index.map do |line, index|
      begin
        JSON.parse(line)
      rescue JSON::ParserError => error
        raise "#{path}:#{index + 1}: malformed JSON: #{error.message}"
      end
    end
    raise "#{path}: empty trace" if records.empty?
    raise "#{path}: missing begin record" unless records.first['type'] == 'begin' && records.first['version'] == 1
    raise "#{path}: missing end record (incomplete trace)" unless records.last['type'] == 'end'
    raise "#{path}: truncated trace cannot be analyzed" if records.any? { |row| row['type'] == 'truncated' } || records.last['truncated'] == true

    ending = records.pop
    records.shift
    raise "#{path}: invalid #{counter} count" unless ending[counter] == records.length
    raise "#{path}: dropped records in complete trace" unless ending['dropped'] == 0
    [records, ending]
  end

  def token_request(path)
    records, = read_trace(path, 'events')
    state = { ids: [], batches: [], ended: false }
    records.each do |row|
      type = row['type']
      raise "#{path}: unexpected record type #{type.inspect}" unless %w[tokens request_end].include?(type)
      request = row['request']
      raise "#{path}: invalid request id" unless request.is_a?(String) && request.match?(/\A\d+\z/)
      raise "#{path}: mixed requests in one run trace" if state[:request] && state[:request] != request
      state[:request] = request
      raise "#{path}: record after request_end" if state[:ended]

      if type == 'tokens'
        offset, time, ids = row.values_at('offset', 'time_ms', 'tokens')
        raise "#{path}: invalid token offset" unless offset.is_a?(Integer) && offset == state[:ids].length
        unless ids.is_a?(Array) && !ids.empty? && ids.all? { |id| id.is_a?(Integer) && id.between?(0, UINT32_MAX) }
          raise "#{path}: invalid emitted token ID batch"
        end
        raise "#{path}: invalid token time" unless finite_nonnegative?(time)
        raise "#{path}: nonmonotonic token time" if state[:batches].any? && time < state[:batches].last[:time_ms]
        state[:batches] << { offset: offset, size: ids.length, time_ms: time }
        state[:ids].concat(ids)
      else
        emitted, time = row.values_at('emitted', 'time_ms')
        raise "#{path}: invalid emitted count" unless emitted.is_a?(Integer) && emitted == state[:ids].length
        raise "#{path}: invalid request end time" unless finite_nonnegative?(time)
        raise "#{path}: request_end precedes emitted tokens" if state[:batches].any? && time < state[:batches].last[:time_ms]
        state[:ended] = true
        state[:end_time_ms] = time
      end
    end
    raise "#{path}: missing request_end" unless state[:ended]
    raise "#{path}: no request/token records" unless state[:request] && !state[:batches].empty?
    state
  end

  def cycle_trace(path)
    records, = read_trace(path, 'cycles')
    rows = records.map do |row|
      raise "#{path}: unexpected non-cycle record" unless row['type'] == 'cycle'
      request, cycle = row.values_at('request', 'cycle')
      raise "#{path}: invalid cycle request id" unless request.is_a?(String) && request.match?(/\A\d+\z/)
      raise "#{path}: invalid cycle index" unless cycle.is_a?(Integer) && cycle >= 0
      %w[command_wall_ns gpu_command_span_ns host_wait_ns verified retained accepted].each do |key|
        raise "#{path}: invalid cycle #{key}" unless row[key].is_a?(Integer) && row[key] >= 0
      end
      output = row['output']
      unless output.is_a?(Array) && !output.empty? && output.all? { |id| id.is_a?(Integer) && id.between?(0, UINT32_MAX) }
        raise "#{path}: invalid cycle output IDs"
      end
      generated_before = row['generated_before']
      raise "#{path}: invalid cycle generated_before" unless generated_before.is_a?(Integer) && generated_before >= 0
      { request: request, cycle: cycle, generated_before: generated_before, output_ids: output,
        command_wall_ns: row['command_wall_ns'], gpu_command_span_ns: row['gpu_command_span_ns'],
        host_wait_ns: row['host_wait_ns'], verified: row['verified'], retained: row['retained'], accepted: row['accepted'] }
    end
    rows
  end

  # Native traces use the public request ID on the token trace and decode-cycle
  # records for that request. Startup warmup cycles use separate synthetic IDs.
  # For the matching ID, each cycle's `output` is the exact newly published
  # token sequence (no repeated anchor); generated_before is its start offset.
  def reconcile_cycles!(token_state, all_cycles, path)
    request = token_state[:request]
    cycles = all_cycles.select { |row| row[:request] == request }
    raise "#{path}: no decode cycles match token request #{request}; cannot reconcile IDs" if cycles.empty?
    offset = 0
    cycles.each_with_index do |cycle, index|
      raise "#{path}: nonsequential cycle index for request #{request}" unless cycle[:cycle] == index
      unless cycle[:generated_before] == offset
        raise "#{path}: cycle #{cycle[:cycle]} generated_before #{cycle[:generated_before]} does not match published-token offset #{offset}"
      end
      offset += cycle[:output_ids].length
    end
    published = token_state[:ids]
    cycle_ids = cycles.flat_map { |row| row[:output_ids] }
    raise "#{path}: first cycle output does not anchor to first published token" unless cycle_ids.first == published.first
    raise "#{path}: terminal cycle output does not anchor to last published token" unless cycle_ids.last == published.last
    raise "#{path}: cycle output IDs do not exactly match published token IDs" unless cycle_ids == published
    { cycles: cycles, ignored_request_ids: (all_cycles.map { |row| row[:request] }.uniq - [request]) }
  end

  def logical_io(run)
    before = run.fetch('logical_io_before') { raise 'run missing logical_io_before counters' }
    after = run.fetch('logical_io_after') { raise 'run missing logical_io_after counters' }
    result = {}
    LOGICAL_IO_KEYS.each do |key|
      left, right = before[key], after[key]
      unless left.is_a?(Integer) && left >= 0 && right.is_a?(Integer) && right >= left
        raise "invalid monotonic logical I/O counter #{key}"
      end
      result[key] = right - left
    end
    result
  end

  def median(values)
    sorted = values.sort
    return nil if sorted.empty?

    mid = sorted.length / 2
    sorted.length.odd? ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2.0
  end

  def analyze_run(run, base_dir)
    %w[workload mode replicate tokens cycles].each do |key|
      raise "run missing #{key}" unless run.key?(key)
    end
    raise 'workload and mode must be nonempty strings' unless [run['workload'], run['mode']].all? { |v| v.is_a?(String) && !v.empty? }
    raise 'replicate must be a positive integer' unless run['replicate'].is_a?(Integer) && run['replicate'].positive?
    resolve = ->(p) { File.expand_path(p, base_dir) }
    tokens = token_request(resolve.call(run['tokens']))
    cycle_path = resolve.call(run['cycles'])
    all_cycles = cycle_trace(cycle_path)
    reconciliation = reconcile_cycles!(tokens, all_cycles, cycle_path)
    first, last = tokens[:batches].first, tokens[:batches].last
    # Splash publishes IDs in batches. Exclude the first emitted batch (TTFT
    # already happened before its timestamp); count later IDs over the interval
    # from that first timestamp through the last token batch timestamp.
    elapsed_ms = last[:time_ms] - first[:time_ms]
    timed_ids = tokens[:ids].length - first[:size]
    rate = timed_ids.positive? && elapsed_ms.positive? ? timed_ids / (elapsed_ms / 1000.0) : nil
    {
      workload: run['workload'], mode: run['mode'], replicate: run['replicate'], request: tokens[:request],
      token_count: tokens[:ids].length, token_ids: tokens[:ids], first_batch_size: first[:size],
      decode_interval_ms: elapsed_ms, timed_token_count: timed_ids, tokens_per_second: rate,
      rate_unavailable_reason: rate ? nil : (timed_ids.zero? ? 'no tokens after first emitted batch' : 'zero-length token interval'),
      request_end_time_ms: tokens[:end_time_ms], cycles: reconciliation[:cycles],
      ignored_cycle_request_ids: reconciliation[:ignored_request_ids],
      completion: completion(run, base_dir),
      logical_io_bytes: logical_io(run), physical_storage_bytes: 'unknown'
    }
  end

  def completion(run, base_dir)
    info = run['completion']
    unless info.is_a?(Hash) && %w[status finish_reason evidence].all? { |key| info[key].is_a?(String) && !info[key].empty? }
      return { status: 'unknown', finish_reason: 'unknown', evidence: nil,
               completion_evidence_matches: false, acceptance_proven: false }
    end
    evidence_path = File.expand_path(info['evidence'], base_dir)
    unless File.file?(evidence_path)
      return { status: info['status'], finish_reason: info['finish_reason'], evidence: info['evidence'],
               completion_evidence_matches: false, acceptance_proven: false,
               evidence_error: 'completion evidence file is missing' }
    end
    evidence = JSON.parse(File.read(evidence_path))
    matched = evidence.is_a?(Hash) && evidence['status'] == info['status'] && evidence['finish_reason'] == info['finish_reason']
    # A matching sidecar only corroborates its own strings. It does not bind to
    # the native request, output, or cancellation/error path, so it never proves
    # acceptance.
    { status: info['status'], finish_reason: info['finish_reason'], evidence: info['evidence'],
      completion_evidence_matches: matched, acceptance_proven: false,
      evidence_error: (matched ? nil : 'completion evidence status/finish_reason mismatch') }
  rescue JSON::ParserError
    { status: info['status'], finish_reason: info['finish_reason'], evidence: info['evidence'],
      completion_evidence_matches: false, acceptance_proven: false,
      evidence_error: 'completion evidence is malformed JSON' }
  end

  def analyze(manifest_path)
    manifest = JSON.parse(File.read(manifest_path))
    runs = manifest.fetch('runs') { raise 'manifest missing runs array' }
    raise 'manifest runs must be a nonempty array' unless runs.is_a?(Array) && !runs.empty?
    identities = runs.map do |run|
      raise 'manifest run must be an object' unless run.is_a?(Hash)
      %w[workload mode replicate].each { |key| raise "run missing #{key}" unless run.key?(key) }
      [run['workload'], run['mode'], run['replicate']]
    end
    raise 'duplicate workload/mode/replicate identity' unless identities.uniq.length == identities.length
    results = runs.map { |run| analyze_run(run, File.dirname(File.expand_path(manifest_path))) }
    workload_groups = results.group_by { |r| [r[:workload], r[:mode]] }
    summaries = workload_groups.map do |(workload, mode), members|
      rates = members.map { |r| r[:tokens_per_second] }
      complete = rates.none?(&:nil?)
      { workload: workload, mode: mode, replicates: members.length, complete: complete,
        incomplete_replicates: members.zip(rates).select { |_run, rate| rate.nil? }.map { |run, _rate| run[:replicate] },
        median_tokens_per_second: complete ? median(rates) : nil,
        individual_tokens_per_second: members.map { |r| { replicate: r[:replicate], rate: r[:tokens_per_second] } } }
    end
    mode_groups = summaries.group_by { |s| s[:mode] }
    across_workloads = mode_groups.map do |mode, groups|
      complete = groups.all? { |group| group[:complete] }
      { mode: mode, complete: complete,
        median_of_workload_medians: complete ? median(groups.map { |g| g[:median_tokens_per_second] }) : nil }
    end
    { measurement: { timing: 'published token IDs after the first emitted batch divided by first-to-last token-batch interval; TTFT excluded',
                     cycle_times: 'individual overlapping command, GPU-span and host-wait values; never summed or labeled SSD time',
                     io_attribution: 'logical counter deltas only; physical storage traffic unknown' },
      acceptance: { status: 'not_assessed', requires_native_request_identity_output_and_finish_validation: true,
                    acceptance_proven: false,
                    all_runs_completion_evidence_matches: results.all? { |r| r[:completion][:completion_evidence_matches] } },
      workload_summaries: summaries, mode_summaries: across_workloads, runs: results }
  rescue JSON::ParserError => error
    raise "#{manifest_path}: malformed manifest JSON: #{error.message}"
  end

  def run(argv)
    options = {}
    parser = OptionParser.new do |opts|
      opts.banner = 'Usage: iq3_baseline_analysis.rb --manifest RUNS.json [--output REPORT.json]'
      opts.on('--manifest PATH', 'JSON manifest listing complete traces for each workload run') { |value| options[:manifest] = value }
      opts.on('--output PATH', 'Write report JSON to PATH (default: stdout)') { |value| options[:output] = value }
      opts.on('-h', '--help', 'Show this help and manifest schema') do
        puts opts
        puts <<~HELP

          Manifest schema (paths relative to the manifest):
            { "runs": [{"workload":"short","mode":"greedy","replicate":1,
              "tokens":"run-token.jsonl","cycles":"run-cycle.jsonl",
              "logical_io_before":{"demand_read_bytes":0,"speculative_read_bytes":0},
              "logical_io_after":{"demand_read_bytes":100,"speculative_read_bytes":20},
              "completion":{"status":"success","finish_reason":"length","evidence":"run-result.json"}}] }

          Each trace must have begin/version=1, a matching end count, zero dropped
          records, and no truncation. Token trace is one request and validates every
          emitted ID, offset and endpoint. In the saved T3a trace, cycle request
          IDs match the public token request ID and outputs are newly published
          IDs. Matching cycles must use that request ID and validate generated-before offsets and their
          complete output sequence must equal the published IDs, including first
          and terminal anchors. Other cycle IDs are reported as warmup/unmatched.
          Missing rate data makes aggregates incomplete. Completion metadata must
          point to evidence JSON whose status and finish_reason are compared;
          that match alone never proves acceptance. Logical I/O values are counter snapshots; this
          tool reports their deltas and always reports physical storage bytes as
          unknown. Rates exclude the first token batch and TTFT, matching the
          existing batch trace convention; the token IDs themselves are retained.
        HELP
        exit 0
      end
    end
    parser.parse!(argv)
    raise parser.to_s unless options[:manifest] && argv.empty?
    report = analyze(options[:manifest])
    json = JSON.pretty_generate(report)
    options[:output] ? File.write(options[:output], "#{json}\n") : puts(json)
  end
end

if $PROGRAM_NAME == __FILE__
  begin
    IQ3BaselineAnalysis.run(ARGV)
  rescue StandardError => error
    warn "iq3_baseline_analysis: #{error.message}"
    exit 1
  end
end
