#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'optparse'
require_relative 'iq3_status_window_audit'

# Fail-closed reducer for per-run receipts. It recomputes rolling windows from
# native /status snapshots instead of trusting a caller's summary numbers.
module IQ3AcceptanceMatrix
  SCHEMA_VERSION = 1
  FOOTPRINT_LIMIT_BYTES = (17.5 * 1024**3).to_i
  REQUIRED_CELLS = {
    'C0' => { prompt_tokens: 128, mode: 'greedy' },
    'C0s' => { prompt_tokens: 128, mode: 'sampled' },
    'C1' => { prompt_tokens: 1_024, mode: 'greedy' },
    'C1s' => { prompt_tokens: 1_024, mode: 'sampled' },
    'C2' => { prompt_tokens: 4_096, mode: 'greedy' },
    'C2s' => { prompt_tokens: 4_096, mode: 'sampled' },
    'C3' => { prompt_tokens: 7_168, mode: 'greedy' },
    'C3s' => { prompt_tokens: 7_168, mode: 'sampled' }
  }.freeze
  PROFILE_RATE_GBPS = {
    '60/3,400' => 5.00,
    '60/3,500' => 4.85,
    '60/3,584' => 4.53
  }.freeze
  PRIMARY_47_CELLS = %w[C0 C0s C1 C1s].freeze
  CELL_MEDIAN_FLOOR = 42.0
  RUN_FLOOR = 41.5
  CELL_RUN_47_FLOOR = 46.0
  PRIMARY_47_MEDIAN = 47.0
  ALL_CELL_47_MEDIAN = 47.0

  class InvalidManifest < StandardError; end

  module_function

  def audit(manifest_path)
    path = File.expand_path(manifest_path)
    manifest = parse_json(path)
    object!(manifest, path, 'manifest')
    equal!(manifest['schema_version'], SCHEMA_VERSION, 'schema_version')
    base = File.dirname(path)
    device = validate_device!(manifest['device'], base)
    memory = validate_memory!(manifest['memory'], base)
    predictor = validate_predictor!(manifest['predictor'], base)
    runs = manifest['runs']
    array!(runs, 'runs')
    expected_count = REQUIRED_CELLS.length * 3
    invalid("runs must contain exactly #{expected_count} records") unless runs.length == expected_count

    seen = {}
    validated = runs.map do |run|
      object!(run, 'runs[]', 'run')
      raw_key = [run['cell'], run['repeat']]
      invalid("duplicate run #{raw_key.join('/')}" ) if seen[raw_key]
      seen[raw_key] = true
    checked = validate_run!(run, base)
      checked
    end
    validate_coverage!(seen)
    cells = summarize_cells(validated)
    profile = device.fetch(:profile)
    if predictor.fetch(:kind) == 'grouped_source'
      group_base_s = grouped_base_wall_seconds(predictor, validated, primary_only: false)
      device_42_pass = predictor.fetch(:physical_bytes) <= 15_240_000_000 &&
                       group_base_s * 1.035 <= 128.0 / 42.0
      device_42_reason = device_42_pass ? 'group physical-byte and 42 wall gates passed' :
                         'group path exceeds the 42 physical-byte or wall-time gate'
    else
      device_42_pass = device.fetch(:rate_gbps) >= PROFILE_RATE_GBPS.fetch(profile)
      device_42_reason = device_42_pass ? 'measured extent rate passed the selected profile ladder' :
                         'measured extent rate is below the selected profile ladder'
    end
    floor_runs_pass = validated.all? { |run| run[:rate] >= RUN_FLOOR && run[:stable] }
    floor_cells_pass = cells.values.all? { |cell| cell[:median_tps] >= CELL_MEDIAN_FLOOR }
    floor_pass = device_42_pass && memory.fetch(:phase_plan_pass) && floor_runs_pass && floor_cells_pass

    target_gate = target_47_gate(device, predictor, memory, validated)
    primary_47_pass = PRIMARY_47_CELLS.all? do |cell|
      cells.fetch(cell)[:median_tps] >= PRIMARY_47_MEDIAN &&
        cells.fetch(cell)[:runs].all? { |run| run[:rate] >= CELL_RUN_47_FLOOR }
    end
    eligible_long = %w[C2 C2s C3 C3s].select do |cell|
      cells.fetch(cell)[:compute_envelope_tps] >= 48.5
    end
    long_47_pass = eligible_long.all? do |cell|
      cells.fetch(cell)[:median_tps] >= PRIMARY_47_MEDIAN &&
        cells.fetch(cell)[:runs].all? { |run| run[:rate] >= CELL_RUN_47_FLOOR }
    end
    all_cell_median = median(cells.values.map { |cell| cell[:median_tps] }.sort)
    target_47_pass = floor_pass && target_gate[:pass] && primary_47_pass && long_47_pass &&
                     all_cell_median >= ALL_CELL_47_MEDIAN

    {
      schema_version: SCHEMA_VERSION,
      source: 'native_status_receipts',
      manifest: path,
      profile: profile,
      device_rate_gbps: device.fetch(:rate_gbps),
      device_42_gate_pass: device_42_pass,
      device_42_gate_reason: device_42_reason,
      memory_phase_plan_pass: memory.fetch(:phase_plan_pass),
      predictor_kind: predictor.fetch(:kind),
      predictor_47_gate_pass: target_gate[:pass],
      predictor_47_gate_reason: target_gate[:reason],
      required_runs: expected_count,
      observed_runs: validated.length,
      cells: cells.transform_values do |cell|
        { median_tok_per_second: cell[:median_tps],
          run_rates: cell[:runs].map { |run| run[:rate] },
          rolling_windows_stable: cell[:runs].all? { |run| run[:stable] } }
      end,
      floor_42_pass: floor_pass,
      target_47_pass: target_47_pass,
      target_47_primary_cells_pass: primary_47_pass,
      target_47_eligible_long_cells: eligible_long,
      target_47_long_cells_pass: long_47_pass,
      eight_cell_median_tok_per_second: all_cell_median
    }
  rescue SystemCallError, IOError => error
    raise InvalidManifest, "#{path}: #{error.class}: #{error.message}"
  end

  def validate_run!(run, base)
    object!(run, 'runs[]', 'run')
    cell = run['cell']
    expected = REQUIRED_CELLS[cell]
    invalid("unknown cell #{cell.inspect}") unless expected
    equal!(run['prompt_tokens'], expected[:prompt_tokens], "#{cell}.prompt_tokens")
    equal!(run['mode'], expected[:mode], "#{cell}.mode")
    repeat = run['repeat']
    invalid("#{cell}.repeat must be 1, 2, or 3") unless [1, 2, 3].include?(repeat)
    generated = run['generation_tokens']
    invalid("#{cell}.generation_tokens must be an integer >= 1024") unless generated.is_a?(Integer) && generated >= 1_024

    snapshots_path = evidence_path!(run['status_snapshots'], base, "#{cell}.status_snapshots")
    report_path = evidence_path!(run['window_report'], base, "#{cell}.window_report")
    window = IQ3StatusWindowAudit.audit(snapshots_path)
    report = parse_json(report_path)
    object!(report, report_path, 'window report')
    validate_window_report!(report, window, cell, repeat)
    invalid("#{cell}/#{repeat}: capture generated #{window.fetch(:generated_tokens)}, expected #{generated}") unless
      window.fetch(:generated_tokens) == generated

    exactness = run['exactness']
    object!(exactness, "#{cell}.exactness", 'exactness receipt')
    allowed_exactness_source = expected[:mode] == 'greedy' ? 'same_int8_reference' : 'sampled_distribution_gate'
    equal!(exactness['source'], allowed_exactness_source, "#{cell}.exactness.source")
    equal!(exactness['passed'], true, "#{cell}.exactness.passed")
    evidence_path!(exactness['receipt'], base, "#{cell}.exactness.receipt")

    footprint = run['footprint']
    object!(footprint, "#{cell}.footprint", 'footprint receipt')
    invalid("#{cell}.footprint.source must be time_l or footprint") unless %w[time_l footprint].include?(footprint['source'])
    bytes = footprint['peak_phys_footprint_bytes']
    invalid("#{cell}.peak_phys_footprint_bytes must be a positive integer") unless bytes.is_a?(Integer) && bytes.positive?
    invalid("#{cell} footprint exceeds 17.5 GiB") if bytes > FOOTPRINT_LIMIT_BYTES
    evidence_path!(footprint['receipt'], base, "#{cell}.footprint.receipt")

    swap = run['swap']
    object!(swap, "#{cell}.swap", 'swap receipt')
    equal!(swap['source'], 'vm.swapusage', "#{cell}.swap.source")
    before_bytes = nonnegative_integer!(swap['before_bytes'], "#{cell}.swap.before_bytes")
    after_bytes = nonnegative_integer!(swap['after_bytes'], "#{cell}.swap.after_bytes")
    invalid("#{cell} host swap grew by #{after_bytes - before_bytes} bytes") if after_bytes > before_bytes
    evidence_path!(swap['receipt'], base, "#{cell}.swap.receipt")

    process = run['process']
    object!(process, "#{cell}.process", 'process receipt')
    equal!(process['count'], 1, "#{cell}.process.count")
    pids = process['pids']
    invalid("#{cell}.process.pids must contain one positive PID") unless
      pids.is_a?(Array) && pids.length == 1 && pids.first.is_a?(Integer) && pids.first.positive?
    evidence_path!(process['receipt'], base, "#{cell}.process.receipt")

    envelope = run['compute_envelope_tps']
    invalid("#{cell}.compute_envelope_tps must be finite and positive") unless
      envelope.is_a?(Numeric) && envelope.finite? && envelope.positive?

    { cell: cell, repeat: repeat, rate: window.fetch(:full_run_tok_per_second),
      stable: window.fetch(:stability_pass), compute_envelope_tps: envelope }
  rescue IQ3StatusWindowAudit::InvalidRun => error
    raise InvalidManifest, "#{cell || 'run'}/#{repeat || '?'} status receipt: #{error.message}"
  end

  def validate_window_report!(report, calculated, cell, repeat)
    equal!(report['source'], 'native_status', "#{cell}/#{repeat}.window.source")
    equal!(report['request_id'], calculated.fetch(:request_id), "#{cell}/#{repeat}.window.request_id")
    equal!(report['generated_tokens'], calculated.fetch(:generated_tokens), "#{cell}/#{repeat}.window.generated_tokens")
    equal!(report['rolling_window_tokens'], IQ3StatusWindowAudit::WINDOW_TOKENS,
           "#{cell}/#{repeat}.window.rolling_window_tokens")
    equal!(report['rolling_step_tokens'], IQ3StatusWindowAudit::SAMPLE_TOKENS,
           "#{cell}/#{repeat}.window.rolling_step_tokens")
    equal!(report['rolling_window_count'], calculated.fetch(:rolling_window_count),
           "#{cell}/#{repeat}.window.rolling_window_count")
    equal!(report['stability_pass'], calculated.fetch(:stability_pass), "#{cell}/#{repeat}.window.stability_pass")
    recorded_rate = report['full_run_tok_per_second']
    unless recorded_rate.is_a?(Numeric) && recorded_rate.finite? &&
           (recorded_rate - calculated.fetch(:full_run_tok_per_second)).abs <= 1e-9
      invalid("#{cell}/#{repeat}.window full-run rate does not match native snapshots")
    end
    windows = report['rolling_windows']
    invalid("#{cell}/#{repeat}.window rolling windows do not match native snapshots") unless
      windows.is_a?(Array) && windows.length == calculated.fetch(:rolling_window_count) &&
      windows.each_with_index.all? do |entry, index|
        expected = calculated.fetch(:rolling_windows)[index]
        entry.is_a?(Hash) && entry['start_tokens'] == expected.fetch(:start_tokens) &&
          entry['end_tokens'] == expected.fetch(:end_tokens) &&
          entry['tok_per_second'].is_a?(Numeric) && entry['tok_per_second'].finite? &&
          (entry['tok_per_second'] - expected.fetch(:tok_per_second)).abs <= 1e-9
      end
  end

  def validate_device!(device, base)
    object!(device, 'device', 'device receipt')
    profile = device['profile']
    invalid("device.profile must be one of #{PROFILE_RATE_GBPS.keys.join(', ')}") unless PROFILE_RATE_GBPS.key?(profile)
    rate = device['rate_gbps']
    invalid('device.rate_gbps must be finite and positive') unless rate.is_a?(Numeric) && rate.finite? && rate.positive?
    equal!(device['source'], 'measured_extent', 'device.source')
    evidence_path!(device['receipt'], base, 'device.receipt')
    { profile: profile, rate_gbps: rate.to_f }
  end

  def validate_memory!(memory, _base)
    object!(memory, 'memory', 'memory gate')
    equal!(memory['source'], 'measured_phase_plan', 'memory.source')
    equal!(memory['phase_plan_pass'], true, 'memory.phase_plan_pass')
    evidence_path!(memory['receipt'], _base, 'memory.receipt')
    { phase_plan_pass: true }
  end

  def validate_predictor!(predictor, _base)
    object!(predictor, 'predictor', 'predictor gate')
    kind = predictor['kind']
    invalid('predictor.kind must name a real measured path; synthetic is not accepted') unless
      %w[real_t4 real_80_70 grouped_source].include?(kind)
    evidence_path!(predictor['receipt'], _base, 'predictor.receipt')
    if kind == 'real_80_70'
      recall = predictor['recall']
      precision = predictor['precision']
      invalid('real_80_70 recall and precision must be numeric in [0, 1]') unless
        recall.is_a?(Numeric) && recall.finite? && recall.between?(0.0, 1.0) &&
        precision.is_a?(Numeric) && precision.finite? && precision.between?(0.0, 1.0)
      bytes = predictor['demand_bytes']
      invalid('real_80_70 demand_bytes must be a positive integer') unless bytes.is_a?(Integer) && bytes.positive?
    elsif kind == 'real_t4'
      bytes = predictor['demand_bytes']
      invalid('real_t4 demand_bytes must be a positive integer') unless bytes.is_a?(Integer) && bytes.positive?
    elsif kind == 'grouped_source'
      bytes = predictor['physical_bytes']
      rate = predictor['rate_gbps']
      invalid('grouped_source physical_bytes must be a positive integer') unless bytes.is_a?(Integer) && bytes.positive?
      invalid('grouped_source rate_gbps must be finite and positive') unless rate.is_a?(Numeric) && rate.finite? && rate.positive?
    end
    {
      kind: kind,
      recall: predictor['recall'],
      precision: predictor['precision'],
      demand_bytes: predictor['demand_bytes'],
      physical_bytes: predictor['physical_bytes'],
      rate_gbps: predictor['rate_gbps']
    }
  end

  def target_47_gate(device, predictor, memory, runs)
    return { pass: false, reason: 'the selected profile is not 60/3,584' } unless device[:profile] == '60/3,584'
    return { pass: false, reason: 'the measured phase memory gate did not pass' } unless memory[:phase_plan_pass]
    case predictor[:kind]
    when 'real_t4'
      pass = predictor[:demand_bytes] <= 13_620_000_000 && device[:rate_gbps] >= 5.05
      reason = predictor[:demand_bytes] > 13_620_000_000 ? 'real T4 demand exceeds 13.62 GB' :
               device[:rate_gbps] < 5.05 ? 'real T4 path requires at least 5.05 GB/s' :
               'real T4 demand and 5.05 GB/s device gates passed'
      { pass: pass, reason: reason }
    when 'real_80_70'
      quality = predictor[:recall] >= 0.80 && predictor[:precision] >= 0.70
      demand = predictor[:demand_bytes] <= 13_620_000_000
      pass = quality && demand && device[:rate_gbps] >= 4.90
      reason = !quality ? 'real predictor is below 80/70 recall/precision' :
               !demand ? 'real predictor demand exceeds 13.62 GB' :
               device[:rate_gbps] < 4.90 ? 'real 80/70 path requires at least 4.90 GB/s' :
               'real 80/70 and 4.90 GB/s device gates passed'
      { pass: pass, reason: reason }
    when 'grouped_source'
      bytes = predictor[:physical_bytes]
      projected_s = grouped_base_wall_seconds(predictor, runs, primary_only: true) * 1.02
      pass = bytes <= 13_620_000_000 && projected_s <= 128.0 / 47.0
      reason = pass ? 'group physical-byte and 47 wall gates passed' :
               'group path exceeds the 47 physical-byte or wall-time gate'
      { pass: pass, reason: reason }
    else
      { pass: false, reason: 'unsupported predictor path' }
    end
  end

  def grouped_base_wall_seconds(predictor, runs, primary_only:)
    rate = predictor[:rate_gbps].to_f
    compute_runs = primary_only ? runs.select { |run| PRIMARY_47_CELLS.include?(run[:cell]) } : runs
    compute_s = compute_runs.map { |run| 128.0 / run[:compute_envelope_tps] }.max
    physical_s = predictor[:physical_bytes] / (rate * 1_000_000_000.0)
    [compute_s, physical_s].max
  end

  def summarize_cells(runs)
    REQUIRED_CELLS.keys.to_h do |cell|
      group = runs.select { |run| run[:cell] == cell }.sort_by { |run| run[:repeat] }
      rates = group.map { |run| run[:rate] }.sort
      [cell, { median_tps: median(rates), runs: group,
               compute_envelope_tps: group.map { |run| run[:compute_envelope_tps] }.min }]
    end
  end

  def validate_coverage!(seen)
    REQUIRED_CELLS.each_key do |cell|
      [1, 2, 3].each do |repeat|
        invalid("missing run #{cell}/#{repeat}") unless seen[[cell, repeat]]
      end
    end
  end

  def evidence_path!(value, base, label)
    nonempty_string!(value, label)
    path = File.expand_path(value, base)
    invalid("#{label} does not exist: #{path}") unless File.file?(path)
    invalid("#{label} is empty: #{path}") unless File.size(path).positive?
    path
  end

  def parse_json(path)
    JSON.parse(File.read(path))
  rescue JSON::ParserError => error
    raise InvalidManifest, "#{path}: malformed JSON: #{error.message}"
  end

  def object!(value, location, label)
    invalid("#{location} must be a #{label} JSON object") unless value.is_a?(Hash)
  end

  def array!(value, label)
    invalid("#{label} must be an array") unless value.is_a?(Array)
  end

  def equal!(actual, expected, label)
    invalid("#{label} must equal #{expected.inspect}; got #{actual.inspect}") unless actual == expected
  end

  def nonempty_string!(value, label)
    invalid("#{label} must be a non-empty string") unless value.is_a?(String) && !value.strip.empty?
  end

  def nonnegative_integer!(value, label)
    invalid("#{label} must be a non-negative integer") unless value.is_a?(Integer) && value >= 0
    value
  end

  def median(sorted)
    middle = sorted.length / 2
    sorted.length.odd? ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2.0
  end

  def invalid(message)
    raise InvalidManifest, message
  end
  private_class_method :parse_json, :object!, :array!, :equal!, :nonempty_string!,
                       :nonnegative_integer!, :median, :invalid
end

if $PROGRAM_NAME == __FILE__
  options = {}
  parser = OptionParser.new do |opts|
    opts.banner = 'Usage: ruby iq3_acceptance_matrix.rb --manifest RUNS.json'
    opts.on('--manifest FILE', 'JSON manifest for 24 measured C-cell runs') { |value| options[:manifest] = value }
  end
  begin
    parser.parse!
    raise IQ3AcceptanceMatrix::InvalidManifest, parser.to_s unless options[:manifest] && ARGV.empty?
    report = IQ3AcceptanceMatrix.audit(options.fetch(:manifest))
    puts JSON.pretty_generate(report)
    exit(report.fetch(:floor_42_pass) ? 0 : 1)
  rescue IQ3AcceptanceMatrix::InvalidManifest => error
    warn error.message
    exit 2
  end
end
