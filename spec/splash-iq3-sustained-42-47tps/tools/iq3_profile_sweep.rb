#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'optparse'
require_relative 'iq3_layout_bytes'
require_relative 'iq3_two_tier_replay'

# Joins exact per-layout arena sizing with the existing logical two-tier replay.
# Read-demand bytes intentionally use the replay's 2.1 MB/expert proxy; they
# are not exact physical I/O or a live performance measurement.
module IQ3ProfileSweep
  class SweepError < StandardError; end

  L1_SLOTS = 60
  PROXY_SLOT_BYTES = 2_100_000
  COMPUTE_SECONDS = 2.642
  OUTPUT_TOKENS = 128
  DEFAULT_L2_SLOTS = [2400, 2600, 2800, 3000, 3200, 3400, 3500, 3584].freeze
  MAX_PROFILES = 32

  module_function

  def run(slot_trace:, layout_inputs: IQ3LayoutBytes::DEFAULT_INPUT, l2_slots: DEFAULT_L2_SLOTS,
          rate_gbps: nil, compute_seconds: COMPUTE_SECONDS, overhead_42: 0.035,
          overhead_47: 0.02, request: 'all', phase: 'decode', coverage: nil,
          precision: nil, seed: 42, moe_routes: nil, trace_output_tokens: OUTPUT_TOKENS)
    validate_options!(l2_slots, rate_gbps, compute_seconds, overhead_42, overhead_47,
                      request, phase, coverage, precision, seed, trace_output_tokens)

    layout_data = JSON.parse(File.read(layout_inputs))
    sizing = IQ3LayoutBytes::Calculator.new(layout_data)
    sizing.report # fail closed if supplied layout geometry does not match the recorded source status
    trace = IQ3TraceValidate.validate(slot_trace)
    pair = moe_routes && IQ3TraceValidate.validate_same_process(slot_trace, moe_routes)
    predictor_mode = if moe_routes
                       'actual_same_process_shadow_predictions'
                     elsif !coverage.nil?
                       'synthetic_coverage_precision'
                     else
                       'none'
                     end

    profiles = l2_slots.map do |capacity|
      exact = sizing.profile(capacity)
      replay = IQ3TwoTierReplay.replay(
        path: slot_trace, l1_slots: L1_SLOTS, l2_slots: capacity,
        slot_bytes: PROXY_SLOT_BYTES, request: request, phase: phase,
        coverage: coverage, precision: precision, seed: seed, moe_routes: moe_routes
      )
      raw_demand_bytes = replay.fetch(:totals).fetch(:ssd_bytes_estimate)
      demand_bytes = (raw_demand_bytes * OUTPUT_TOKENS.to_f / trace_output_tokens).round
      make_profile(exact, replay, demand_bytes, rate_gbps, compute_seconds,
                   overhead_42, overhead_47, raw_demand_bytes, trace_output_tokens)
    end

    {
      schema_version: 1,
      classification: moe_routes ? 'same_process_real_predictor_replay_projection' : 'exploratory_projection',
      predictor_mode: predictor_mode,
      same_process_pid: pair&.pid,
      inputs: {
        slot_trace: File.expand_path(slot_trace),
        slot_trace_records: trace.records,
        slot_trace_pid: trace.pid,
        moe_routes: moe_routes && File.expand_path(moe_routes),
        layout_inputs: File.expand_path(layout_inputs),
        l1_slots_per_block: L1_SLOTS,
        l2_slots: l2_slots,
        replay_slot_bytes_proxy: PROXY_SLOT_BYTES,
        measured_rate_gbps: rate_gbps,
        compute_envelope_seconds: compute_seconds,
        overhead_42: overhead_42,
        overhead_47: overhead_47,
        trace_output_tokens: trace_output_tokens,
        request: request,
        phase: phase
      },
      profiles: profiles,
      limitations: [
        'arena bytes are exact for the supplied layout inputs and provisional block-weighted L2 distribution',
        'SSD demand bytes use a uniform 2.1 MB/expert proxy, not layout-sized payloads or measured physical I/O',
        'projected tok/s uses max(compute envelope, proxy demand / rate) and adds the configured overhead; it is not live throughput',
        'short, synthetic, or unpaired traces are exploratory and cannot qualify a profile',
        'even a same-process real-predictor replay is not live SSD, footprint, swap, or sustained acceptance evidence'
      ]
    }
  rescue JSON::ParserError, KeyError, ArgumentError, RuntimeError, SystemCallError => e
    raise SweepError, e.message
  end

  def make_profile(exact, replay, demand_bytes, rate_gbps, compute_seconds, overhead_42, overhead_47,
                   raw_demand_bytes, trace_output_tokens)
    demand_gb = demand_bytes / 1_000_000_000.0
    read_seconds = rate_gbps && demand_gb / rate_gbps
    base_seconds = read_seconds ? [compute_seconds, read_seconds].max : nil
    projected_42 = base_seconds && OUTPUT_TOKENS / (base_seconds * (1.0 + overhead_42))
    projected_47 = base_seconds && OUTPUT_TOKENS / (base_seconds * (1.0 + overhead_47))
    totals = replay.fetch(:totals)
    {
      l2_slots: exact.fetch('l2_slots'),
      l2_slots_by_layout: exact.fetch('l2_slots_by_layout'),
      exact_arena_bytes: exact.fetch('arena_bytes'),
      projected_phys_footprint_after_prefill_release_bytes:
        exact.fetch('projected_phys_footprint_after_prefill_release_bytes'),
      projected_phys_footprint_at_max_context_bytes:
        exact.fetch('projected_phys_footprint_at_max_context_bytes'),
      excess_over_os_cap_at_max_context_bytes:
        exact.fetch('excess_over_os_cap_at_max_context_bytes'),
      fits_decode_plan_projection:
        exact.fetch('excess_over_decode_plan_cap_after_prefill_release_bytes') <= 0,
      fits_os_cap_projection: exact.fetch('excess_over_os_cap_at_max_context_bytes') <= 0,
      replay: {
        l1_misses: totals.fetch(:l1_misses),
        l2_hits: totals.fetch(:l2_hits),
        ssd_misses: totals.fetch(:ssd_misses),
        raw_demand_bytes_proxy: raw_demand_bytes,
        trace_output_tokens: trace_output_tokens,
        demand_bytes_proxy: demand_bytes,
        demand_gb_proxy: demand_gb,
        prediction_mode: replay.fetch(:prediction_mode)
      },
      required_rate_gbps_for_42: required_rate(demand_gb, 42.0, overhead_42),
      required_rate_gbps_for_47: required_rate(demand_gb, 47.0, overhead_47),
      projected_read_seconds_at_rate: read_seconds,
      projected_tok_s_at_rate_with_42_overhead: projected_42,
      projected_tok_s_at_rate_with_47_overhead: projected_47,
      projection_meets_42: !!(projected_42 && projected_42 >= 42.0 &&
                                exact.fetch('excess_over_os_cap_at_max_context_bytes') <= 0),
      projection_meets_47: !!(projected_47 && projected_47 >= 47.0 &&
                                exact.fetch('excess_over_os_cap_at_max_context_bytes') <= 0)
    }
  end
  private_class_method :make_profile

  def required_rate(demand_gb, target_tps, overhead)
    budget_seconds = OUTPUT_TOKENS / target_tps
    demand_gb * (1.0 + overhead) / budget_seconds
  end
  private_class_method :required_rate

  def validate_options!(l2_slots, rate_gbps, compute_seconds, overhead_42, overhead_47,
                        request, phase, coverage, precision, seed, trace_output_tokens)
    unless l2_slots.is_a?(Array) && !l2_slots.empty? && l2_slots.length <= MAX_PROFILES &&
           l2_slots.all? { |value| value.is_a?(Integer) && value >= 0 && value < 0xffff_ffff } &&
           l2_slots.uniq.length == l2_slots.length
      raise SweepError, "l2_slots must contain 1..#{MAX_PROFILES} unique non-negative integers"
    end
    unless rate_gbps.nil? || (rate_gbps.is_a?(Numeric) && rate_gbps.finite? && rate_gbps.positive?)
      raise SweepError, 'rate_gbps must be finite and positive'
    end
    unless compute_seconds.is_a?(Numeric) && compute_seconds.finite? && compute_seconds.positive?
      raise SweepError, 'compute_seconds must be finite and positive'
    end
    [overhead_42, overhead_47].each do |overhead|
      unless overhead.is_a?(Numeric) && overhead.finite? && overhead >= 0 && overhead < 1
        raise SweepError, 'overhead values must be finite and in [0,1)'
      end
    end
    raise SweepError, 'request must be a non-empty id or "all"' unless request.is_a?(String) && !request.empty?
    raise SweepError, 'phase must be prefill, decode, or all' unless %w[prefill decode all].include?(phase)
    if coverage.nil? != precision.nil?
      raise SweepError, 'coverage and precision must be supplied together'
    end
    raise SweepError, 'seed must be an integer' unless seed.is_a?(Integer)
    unless trace_output_tokens.is_a?(Integer) && trace_output_tokens.positive?
      raise SweepError, 'trace_output_tokens must be a positive integer'
    end
  end
  private_class_method :validate_options!

  def parse_l2_list(text)
    values = text.split(',', -1).map do |part|
      raise SweepError, 'L2 slot list contains an empty entry' if part.empty?
      Integer(part, 10)
    end
    values
  rescue ArgumentError
    raise SweepError, 'L2 slot list must be comma-separated non-negative integers'
  end
  private_class_method :parse_l2_list
end

if $PROGRAM_NAME == __FILE__
  options = {
    layout_inputs: IQ3LayoutBytes::DEFAULT_INPUT,
    l2_slots: IQ3ProfileSweep::DEFAULT_L2_SLOTS,
    rate_gbps: nil,
    compute_seconds: IQ3ProfileSweep::COMPUTE_SECONDS,
    overhead_42: 0.035,
    overhead_47: 0.02,
    request: 'all',
    phase: 'decode',
    coverage: nil,
    precision: nil,
    seed: 42,
    moe_routes: nil,
    trace_output_tokens: IQ3ProfileSweep::OUTPUT_TOKENS
  }
  parser = OptionParser.new do |opts|
    opts.banner = 'Usage: iq3_profile_sweep.rb SLOT_TRACE.jsonl[.gz] [options]'
    opts.on('--layout-inputs PATH', 'Exact source layout input JSON') { |value| options[:layout_inputs] = value }
    opts.on('--l2-slots LIST', 'Comma-separated L2 capacities (default: target profile ladder)') do |value|
      options[:l2_slots] = IQ3ProfileSweep.send(:parse_l2_list, value)
    end
    opts.on('--rate-gbps RATE', Float, 'Measured read rate; optional (measurement extent must match)') do |value|
      options[:rate_gbps] = value
    end
    opts.on('--compute-seconds SECONDS', Float, '128-token zero-host-gap envelope (default: 2.642)') do |value|
      options[:compute_seconds] = value
    end
    opts.on('--overhead-42 FRACTION', Float, 'Unhidden overhead fraction for 42 projection') do |value|
      options[:overhead_42] = value
    end
    opts.on('--overhead-47 FRACTION', Float, 'Unhidden overhead fraction for 47 projection') do |value|
      options[:overhead_47] = value
    end
    opts.on('--request ID', 'Request id or all (default: all)') { |value| options[:request] = value }
    opts.on('--phase NAME', %w[prefill decode all], 'Scored phase (default: decode)') { |value| options[:phase] = value }
    opts.on('--coverage FRACTION', Float, 'Synthetic predictor coverage (exploratory only)') do |value|
      options[:coverage] = value
    end
    opts.on('--precision FRACTION', Float, 'Synthetic predictor precision (requires --coverage)') do |value|
      options[:precision] = value
    end
    opts.on('--seed N', Integer, 'Synthetic predictor seed (default: 42)') { |value| options[:seed] = value }
    opts.on('--trace-output-tokens N', Integer, 'Outputs represented by the trace; demand is normalized to 128') do |value|
      options[:trace_output_tokens] = value
    end
    opts.on('--moe-routes PATH', 'Actual MoE trace; must share positive PID with slot trace') do |value|
      options[:moe_routes] = value
    end
    opts.on('-h', '--help', 'Show help') { puts opts; exit 0 }
  end

  begin
    parser.parse!
    raise IQ3ProfileSweep::SweepError, parser.to_s unless ARGV.length == 1
    puts JSON.pretty_generate(IQ3ProfileSweep.run(slot_trace: ARGV.fetch(0), **options))
  rescue OptionParser::ParseError, IQ3ProfileSweep::SweepError,
         IQ3TwoTierReplay::ReplayError, IQ3TraceValidate::InvalidTrace => e
    warn e.message
    exit 2
  end
end
