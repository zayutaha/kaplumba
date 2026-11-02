#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'optparse'
require_relative 'iq3_layout_bytes'

# Finds the largest logical L2 capacity whose exact source-layout arena fits
# both the post-prefill decode plan and max-context OS footprint projections.
# This is a projection from a matched 9,200 MiB footprint, not live approval.
module IQ3MemoryCapacity
  class CapacityError < StandardError; end

  L1_SLOTS_PER_BLOCK = 60
  RECLAIM_INVENTORY = [
    { name: 'pipeline reserve', bytes: 268_435_456, status: 'accounting bound, not a releasable buffer' },
    { name: 'runtime overhead reserve', bytes: 536_870_912, status: 'accounting bound, not a releasable buffer' },
    { name: 'Qwen state staging', bytes: 118_751_232, status: 'live buffer used for state-file writes' },
    { name: 'expert miss staging', bytes: 880_803_840, status: 'live operational staging, retained in baseline' },
    { name: 'shared prefill scratch', bytes: 1_988_165_632, status: 'persistent; no safe release/restore lifecycle established' }
  ].freeze

  module_function

  def solve(layout_inputs: IQ3LayoutBytes::DEFAULT_INPUT,
            max_context_growth_bytes: nil,
            assumed_prefill_release_bytes: 0,
            assumed_physical_reclaim_bytes: 0,
            os_cap_bytes: nil,
            decode_cap_bytes: nil)
    data = JSON.parse(File.read(layout_inputs))
    calculator = IQ3LayoutBytes::Calculator.new(data)
    calculator.report # check source geometry against measured current status before projecting
    projection = data.fetch('memory_projection')
    geometry = data.fetch('geometry')

    growth_defaulted = max_context_growth_bytes.nil?
    growth = growth_defaulted ? projection.fetch('max_context_growth_estimate_bytes') : max_context_growth_bytes
    prefill_release = assumed_prefill_release_bytes
    physical_reclaim = assumed_physical_reclaim_bytes
    os_cap = os_cap_bytes || projection.fetch('os_cap_bytes')
    decode_cap = decode_cap_bytes || projection.fetch('decode_plan_cap_bytes')
    validate!(growth, prefill_release, physical_reclaim, os_cap, decode_cap, projection)

    blocks = data.fetch('layouts').sum { |layout| layout.fetch('blocks') }
    experts_per_block = geometry.fetch('experts_per_block')
    if experts_per_block < L1_SLOTS_PER_BLOCK
      raise CapacityError, 'experts_per_block is smaller than the fixed L1 reservation'
    end
    max_l2_slots = (experts_per_block - L1_SLOTS_PER_BLOCK) * blocks
    points = (0..max_l2_slots).map do |capacity|
      exact = calculator.profile(capacity)
      decode_bytes = projection.fetch('baseline_phys_footprint_bytes') +
                     exact.fetch('arena_bytes') - projection.fetch('baseline_arena_bytes') -
                     prefill_release - physical_reclaim
      os_bytes = decode_bytes + growth
      {
        l2_slots: capacity,
        exact: exact,
        projected_decode_footprint_bytes: decode_bytes,
        projected_max_context_footprint_bytes: os_bytes,
        decode_cap_slack_bytes: decode_cap - decode_bytes,
        os_cap_slack_bytes: os_cap - os_bytes,
        fits_decode_cap: decode_bytes <= decode_cap,
        fits_os_cap: os_bytes <= os_cap
      }
    end

    feasible = points.select { |point| point.fetch(:fits_decode_cap) && point.fetch(:fits_os_cap) }
    chosen = feasible.max_by { |point| point.fetch(:l2_slots) }
    minimum = points.first
    next_point = chosen && points[chosen.fetch(:l2_slots) + 1]

    {
      schema_version: 1,
      classification: 'memory_projection_only_live_profile_not_approved',
      feasible_profile_exists: !chosen.nil?,
      maximum_l2_slots: chosen&.fetch(:l2_slots),
      maximum_profile: chosen && public_profile(chosen),
      minimum_profile_if_infeasible: chosen ? nil : public_profile(minimum),
      next_capacity_profile: next_point && public_profile(next_point),
      limiting_cap_at_next_capacity: if chosen
                                      next_point ? limiting_caps(next_point) : 'expert_universe'
                                    else
                                      limiting_caps(minimum)
                                    end,
      capacities_checked: points.length,
      maximum_l2_slots_from_expert_universe: max_l2_slots,
      assumptions: {
        measured_baseline_phys_footprint_bytes: projection.fetch('baseline_phys_footprint_bytes'),
        measured_baseline_profile: 'matched 9,200 MiB profile; not a measured 8k-context candidate run',
        measured_current_arena_bytes: projection.fetch('baseline_arena_bytes'),
        max_context_growth_bytes: growth,
        max_context_growth_status: growth_defaulted ? 'unverified estimate from layout-inputs.json' : 'explicit user-supplied scenario, not measured here',
        assumed_prefill_release_bytes: prefill_release,
        prefill_release_status: prefill_release.zero? ? 'none counted; current runtime has no safe release/restore lifecycle' : 'scenario assumption; not measured or implemented',
        assumed_other_physical_reclaim_bytes: physical_reclaim,
        physical_reclaim_status: physical_reclaim.zero? ? '0 B safe physical reclaim identified by source audit' : 'scenario assumption; not proven by source audit',
        os_cap_bytes: os_cap,
        decode_cap_bytes: decode_cap,
        footprint_formula: 'measured baseline + exact candidate arena - measured current arena - assumed releases/reclaim; add max-context growth for OS cap',
        read_demand_note: 'not calculated here; any replay demand remains a 2.1 MB/expert proxy, not physical I/O'
      },
      reclaim_inventory: RECLAIM_INVENTORY.map do |item|
        item.merge(usable_as_proven_reclaim_bytes: 0)
      end,
      limitations: [
        growth_defaulted ? 'the +200,000,000 B max-context growth in the supplied layout inputs is an estimate, not a measured 8k-context footprint delta' : 'the selected max-context growth is a scenario input, not measured 8k-context footprint evidence',
        'the exact arena uses provisional block-weighted L2 distribution and exact source layout geometry',
        'the matched baseline is a measured 9,200 MiB profile; candidate cache, prefill lifecycle and max-context peaks were not measured',
        'capacity fit is arithmetic only; no cache profile is memory-approved until a live max-context phys_footprint run passes',
        'any associated demand estimate is still a uniform 2.1 MB/expert proxy, not measured physical SSD traffic'
      ]
    }
  rescue JSON::ParserError, KeyError, ArgumentError, RuntimeError, SystemCallError => e
    raise CapacityError, e.message
  end

  def validate!(growth, prefill_release, physical_reclaim, os_cap, decode_cap, projection)
    {
      max_context_growth_bytes: growth,
      assumed_prefill_release_bytes: prefill_release,
      assumed_physical_reclaim_bytes: physical_reclaim
    }.each do |name, value|
      unless value.is_a?(Integer) && value >= 0
        raise CapacityError, "#{name} must be a non-negative integer"
      end
    end
    { os_cap_bytes: os_cap, decode_cap_bytes: decode_cap }.each do |name, value|
      unless value.is_a?(Integer) && value.positive?
        raise CapacityError, "#{name} must be a positive integer"
      end
    end
    scratch = projection.fetch('prefill_scratch_bytes')
    raise CapacityError, "assumed_prefill_release_bytes exceeds recorded scratch (#{scratch})" if prefill_release > scratch
    non_arena_baseline = projection.fetch('baseline_phys_footprint_bytes') -
                         projection.fetch('baseline_arena_bytes')
    if prefill_release + physical_reclaim > non_arena_baseline
      raise CapacityError, 'assumed releases exceed measured non-arena baseline footprint'
    end
  end
  private_class_method :validate!

  def public_profile(point)
    exact = point.fetch(:exact)
    {
      l2_slots: point.fetch(:l2_slots),
      l2_slots_by_layout: exact.fetch('l2_slots_by_layout'),
      exact_arena_bytes: exact.fetch('arena_bytes'),
      projected_decode_footprint_bytes: point.fetch(:projected_decode_footprint_bytes),
      projected_max_context_footprint_bytes: point.fetch(:projected_max_context_footprint_bytes),
      decode_cap_slack_bytes: point.fetch(:decode_cap_slack_bytes),
      os_cap_slack_bytes: point.fetch(:os_cap_slack_bytes),
      fits_decode_cap: point.fetch(:fits_decode_cap),
      fits_os_cap: point.fetch(:fits_os_cap)
    }
  end
  private_class_method :public_profile

  def limiting_caps(point)
    return nil unless point

    caps = []
    caps << 'decode_cap' unless point.fetch(:fits_decode_cap)
    caps << 'os_cap' unless point.fetch(:fits_os_cap)
    caps.empty? ? 'both_still_fit' : caps
  end
  private_class_method :limiting_caps
end

if $PROGRAM_NAME == __FILE__
  options = {}
  parser = OptionParser.new do |opts|
    opts.banner = 'Usage: iq3_memory_capacity.rb [options]'
    opts.on('--layout-inputs PATH', 'Exact layout and measured-baseline input JSON') do |value|
      options[:layout_inputs] = value
    end
    opts.on('--max-context-growth-bytes N', Integer, 'Override the unverified 8k-growth estimate') do |value|
      options[:max_context_growth_bytes] = value
    end
    opts.on('--assume-prefill-release-bytes N', Integer, 'Explicit hypothetical release; default 0') do |value|
      options[:assumed_prefill_release_bytes] = value
    end
    opts.on('--assume-other-physical-reclaim-bytes N', Integer, 'Explicit hypothetical reclaim separate from prefill; default 0') do |value|
      options[:assumed_physical_reclaim_bytes] = value
    end
    opts.on('--os-cap-bytes N', Integer, 'Override OS footprint cap') { |value| options[:os_cap_bytes] = value }
    opts.on('--decode-cap-bytes N', Integer, 'Override decode plan cap') { |value| options[:decode_cap_bytes] = value }
    opts.on('-h', '--help', 'Show help') { puts opts; exit 0 }
  end

  begin
    parser.parse!
    raise IQ3MemoryCapacity::CapacityError, parser.to_s unless ARGV.empty?
    puts JSON.pretty_generate(IQ3MemoryCapacity.solve(**options))
  rescue OptionParser::ParseError, IQ3MemoryCapacity::CapacityError => e
    warn e.message
    exit 2
  end
end
