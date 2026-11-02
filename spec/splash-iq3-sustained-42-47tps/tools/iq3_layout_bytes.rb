#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'

module IQ3LayoutBytes
DEFAULT_INPUT = File.expand_path('../evidence/t0.3-memory/layout-inputs.json', __dir__)

class Calculator
  def initialize(data)
    @data = data
    @geometry = data.fetch('geometry')
    @formats = data.fetch('quant_formats')
    @layouts = data.fetch('layouts')
    @alignment = @geometry.fetch('weight_alignment_bytes')
    validate!
  end

  def report
    current = @layouts.sum do |layout|
      layout.fetch('blocks') * arena_bytes(layout, @geometry.fetch('current_slots_per_block'))
    end
    l1 = l1_arena_bytes
    raise "current arena mismatch: computed #{current}, status #{@geometry.fetch('current_arena_bytes_from_status')}" unless
      current == @geometry.fetch('current_arena_bytes_from_status')

    {
      'source_commit' => @data.fetch('source_commit'),
      'layout_rule' => 'L2 slots apportioned by block count with largest remainder; L1 and L2 share one aligned arena per layout; provisional distribution, not trace-optimized',
      'current_arena_bytes' => current,
      'l1_arena_bytes_at_60_per_block' => l1,
      'layouts' => layout_report,
      'profiles' => @data.fetch('l2_profiles').map { |l2| profile_report(l2, l1) }
    }
  end

  # Exact per-layout arena sizing for an arbitrary global L2 capacity using
  # the same provisional block-weighted distribution as report.
  def profile(l2_slots)
    unless l2_slots.is_a?(Integer) && l2_slots >= 0 && l2_slots < 0xffff_ffff
      raise ArgumentError, 'l2_slots must be an integer in [0, UINT32_MAX)'
    end

    profile_report(l2_slots, l1_arena_bytes)
  end

  private

  def validate!
    blocks = @layouts.sum { |layout| layout.fetch('blocks') }
    raise "layout block count must be 48, got #{blocks}" unless blocks == 48
    @layouts.each do |layout|
      raise 'each layout must have three projection formats' unless layout.fetch('formats').length == 3
      layout.fetch('formats').each do |id|
        raise "missing quant format #{id}" unless @formats.key?(id.to_s)
      end
    end
  end

  def l1_arena_bytes
    @layouts.sum { |layout| layout.fetch('blocks') * arena_bytes(layout, 60) }
  end

  def align(bytes)
    (bytes + @alignment - 1) & ~(@alignment - 1)
  end

  def planes(layout, projection)
    format = @formats.fetch(layout.fetch('formats').fetch(projection).to_s)
    rows = [@geometry.fetch('expert_intermediate_size'),
            @geometry.fetch('expert_intermediate_size'),
            @geometry.fetch('hidden_size')].fetch(projection)
    columns = [@geometry.fetch('hidden_size'),
               @geometry.fetch('hidden_size'),
               @geometry.fetch('expert_intermediate_size')].fetch(projection)
    groups = columns / 32
    [rows * groups * format.fetch('plane0_bytes'),
     rows * groups * format.fetch('plane1_bytes'),
     rows * (groups / format.fetch('meta_groups')) * format.fetch('meta_bytes')]
  end

  def arena_bytes(layout, slots)
    3.times.sum { |projection| planes(layout, projection).sum { |bytes| align(slots * bytes) } }
  end

  def distribute(total)
    block_count = @layouts.sum { |layout| layout.fetch('blocks') }
    parts = @layouts.map do |layout|
      weighted = total * layout.fetch('blocks')
      { 'slots' => weighted / block_count, 'remainder' => weighted % block_count }
    end
    remaining = total - parts.sum { |part| part.fetch('slots') }
    remaining.times do
      winner = parts.each_index.max_by { |index| [parts[index].fetch('remainder'), -index] }
      parts[winner]['slots'] += 1
      parts[winner]['remainder'] = 0
    end
    parts.map { |part| part.fetch('slots') }
  end

  def layout_report
    @layouts.each_with_index.map do |layout, index|
      actual = arena_bytes(layout, @geometry.fetch('current_slots_per_block'))
      expected = layout.fetch('status_arena_bytes_per_block')
      raise "layout #{index} status mismatch: computed #{actual}, status #{expected}" unless actual == expected
      {
        'formats' => layout.fetch('formats'),
        'blocks' => layout.fetch('blocks'),
        'status_arena_bytes_per_block_at_86' => actual,
        'arena_bytes_per_block_at_60' => arena_bytes(layout, 60)
      }
    end
  end

  def profile_report(l2, l1_bytes)
    l2_by_layout = distribute(l2)
    total = @layouts.each_with_index.sum do |layout, index|
      arena_bytes(layout, 60 * layout.fetch('blocks') + l2_by_layout.fetch(index))
    end
    slots = 60 * 48 + l2
    proxy = slots * @geometry.fetch('proxy_bytes_per_slot')
    projection = @data.fetch('memory_projection')
    prefill_released = projection.fetch('baseline_phys_footprint_bytes') + total -
                       projection.fetch('baseline_arena_bytes') -
                       projection.fetch('prefill_scratch_bytes')
    max_context = prefill_released + projection.fetch('max_context_growth_estimate_bytes')
    {
      'l1_slots_per_block' => 60,
      'l2_slots' => l2,
      'l2_slots_by_layout' => l2_by_layout,
      'total_slots_by_layout' => l2_by_layout.each_with_index.map { |slots, index| slots + 60 * @layouts[index].fetch('blocks') },
      'arena_bytes' => total,
      'arena_gb' => total / 1_000_000_000.0,
      'l1_arena_bytes' => l1_bytes,
      'equal_2_1mb_proxy_bytes' => proxy,
      'difference_vs_proxy_bytes' => total - proxy,
      'projected_phys_footprint_after_prefill_release_bytes' => prefill_released,
      'projected_phys_footprint_after_prefill_release_gb' => prefill_released / 1_000_000_000.0,
      'projected_phys_footprint_at_max_context_bytes' => max_context,
      'projected_phys_footprint_at_max_context_gb' => max_context / 1_000_000_000.0,
      'excess_over_os_cap_at_max_context_bytes' => max_context - projection.fetch('os_cap_bytes'),
      'excess_over_decode_plan_cap_after_prefill_release_bytes' => prefill_released - projection.fetch('decode_plan_cap_bytes')
    }
  end
end
end

if $PROGRAM_NAME == __FILE__
  input = ARGV.fetch(0, IQ3LayoutBytes::DEFAULT_INPUT)
  data = JSON.parse(File.read(input))
  puts JSON.pretty_generate(IQ3LayoutBytes::Calculator.new(data).report)
end
