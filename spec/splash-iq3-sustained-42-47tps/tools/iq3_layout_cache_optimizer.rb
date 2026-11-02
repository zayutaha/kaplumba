#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'optparse'
require 'tmpdir'
require 'zlib'
require_relative 'iq3_layout_bytes'
require_relative 'iq3_memory_capacity'
require_relative 'iq3_trace_validate'
require_relative 'iq3_two_tier_replay'

# Offline byte-budget search over per-layout L2 capacities. L1 stays fixed per
# block; each layout's L1+L2 slots share one exactly aligned arena.
module IQ3LayoutCacheOptimizer
  class OptimizationError < StandardError; end

  SPEC_DIR = File.expand_path('..', __dir__)
  DEFAULT_SLOT_TRACE = File.expand_path('../../splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz', __dir__)
  DEFAULT_MEMORY_CAPACITY = File.join(SPEC_DIR, 'evidence/t0.3-memory/memory-capacity.json')
  DEFAULT_L1_SLOTS_PER_BLOCK = 60
  DEFAULT_PHASE = 'decode'
  MAX_LAYOUTS = 32

  module_function

  def run(slot_trace: DEFAULT_SLOT_TRACE, layout_inputs: IQ3LayoutBytes::DEFAULT_INPUT,
          memory_capacity: DEFAULT_MEMORY_CAPACITY, byte_budget: nil,
          comparison_l2_slots: nil, l1_slots_per_block: DEFAULT_L1_SLOTS_PER_BLOCK,
          request: 'all', phase: DEFAULT_PHASE)
    validate_options!(byte_budget, comparison_l2_slots, l1_slots_per_block, request, phase)
    data = JSON.parse(File.read(layout_inputs))
    calculator = IQ3LayoutBytes::Calculator.new(data)
    calculator.report # fail closed on source/status mismatches before searching
    capacity_report = memory_capacity && JSON.parse(File.read(memory_capacity))
    budget, budget_source, comparison_l2_slots = resolve_budget(
      byte_budget, comparison_l2_slots, capacity_report
    )
    layouts = data.fetch('layouts')
    raise OptimizationError, "layout count must be 1..#{MAX_LAYOUTS}" unless layouts.length.between?(1, MAX_LAYOUTS)
    experts_per_block = data.fetch('geometry').fetch('experts_per_block')
    if l1_slots_per_block > experts_per_block
      raise OptimizationError, "l1_slots_per_block #{l1_slots_per_block} exceeds experts_per_block #{experts_per_block}"
    end

    trace_info = IQ3TraceValidate.validate(slot_trace)
    accesses, = IQ3TwoTierReplay.parse_route_trace(slot_trace)
    block_layout = parse_block_layout(slot_trace, data)
    selected = select_accesses(accesses, block_layout, request, phase, prefill_seed: true)
    cold_decode_selected = if phase == 'decode'
                             select_accesses(accesses, block_layout, request, 'decode', prefill_seed: false)
                           end
    source_bytes = layouts.map { |layout| source_expert_bytes(layout, data) }
    streams = build_l1_miss_streams(selected, block_layout, layouts.length, l1_slots_per_block)
    cold_decode_streams = if cold_decode_selected
                            build_l1_miss_streams(cold_decode_selected, block_layout, layouts.length,
                                                  l1_slots_per_block)
                          end
    alignment = data.fetch('geometry').fetch('weight_alignment_bytes')
    validate_alignment!(alignment)
    fixed_l1_bytes_by_layout = layouts.each_with_index.map do |layout, index|
      arena_bytes(calculator, layout, l1_slots_per_block * layout.fetch('blocks'), index)
    end
    fixed_l1_bytes = fixed_l1_bytes_by_layout.sum
    raise OptimizationError, "byte_budget #{budget} is smaller than fixed L1 arena #{fixed_l1_bytes}" if budget < fixed_l1_bytes

    if comparison_l2_slots.nil?
      comparison_l2_slots = max_block_weighted_l2_slots_under_budget(
        calculator, layouts, fixed_l1_bytes_by_layout, l1_slots_per_block,
        experts_per_block, budget
      )
    end
    max_comparison_slots = (experts_per_block - l1_slots_per_block) * layouts.sum { |layout| layout.fetch('blocks') }
    if comparison_l2_slots > max_comparison_slots
      raise OptimizationError, "comparison_l2_slots #{comparison_l2_slots} exceeds remaining expert universe #{max_comparison_slots}"
    end
    baseline_allocation = distribute_by_blocks(comparison_l2_slots, layouts)
    baseline = profile_for(baseline_allocation, streams, source_bytes, calculator, layouts,
                           l1_slots_per_block, fixed_l1_bytes_by_layout, score_phase: phase)
    if baseline.fetch(:arena_bytes) > budget
      raise OptimizationError, "comparison allocation (#{comparison_l2_slots} L2 slots) exceeds byte_budget #{budget}"
    end
    options_by_layout = build_options(streams, source_bytes, calculator, layouts,
                                      experts_per_block,
                                      l1_slots_per_block, fixed_l1_bytes_by_layout,
                                      fixed_l1_bytes, budget, alignment)
    optimized_state = optimize(options_by_layout, (budget - fixed_l1_bytes) / alignment)
    optimized_allocation = optimized_state.fetch(:allocation)
    optimized = profile_for(optimized_allocation, streams, source_bytes, calculator, layouts,
                            l1_slots_per_block, fixed_l1_bytes_by_layout, score_phase: phase)
    if optimized.fetch(:arena_bytes) > budget
      raise OptimizationError, 'optimizer returned an allocation above the byte budget'
    end
    cold_decode = if cold_decode_streams
                    {
                      comparison_block_weighted_allocation: profile_for(
                        baseline_allocation, cold_decode_streams, source_bytes, calculator,
                        layouts, l1_slots_per_block, fixed_l1_bytes_by_layout, score_phase: 'decode'
                      ),
                      optimized_allocation: profile_for(
                        optimized_allocation, cold_decode_streams, source_bytes, calculator,
                        layouts, l1_slots_per_block, fixed_l1_bytes_by_layout, score_phase: 'decode'
                      )
                    }
                  end

    {
      schema_version: 1,
      classification: 'exploratory_short_trace_exact_layout_payload_projection',
      objective: 'minimize source-demand payload bytes under exact aligned arena byte cap',
      inputs: {
        slot_trace: File.expand_path(slot_trace),
        slot_trace_records: trace_info.records,
        slot_trace_pid: trace_info.pid,
        layout_inputs: File.expand_path(layout_inputs),
        memory_capacity: memory_capacity && File.expand_path(memory_capacity),
        byte_budget_bytes: budget,
        byte_budget_source: budget_source,
        comparison_l2_slots: comparison_l2_slots,
        l1_slots_per_block: l1_slots_per_block,
        request: request,
        phase: phase,
        decode_cache_state: phase == 'decode' ? 'warm replay seeds from preceding prefill; cold decode projection also reported' : nil,
        mapped_blocks: block_layout.length,
        source_read_unit: 'sum(rows * quantized native row bytes) for the expert; excludes page-read amplification'
      },
      layout_source_bytes: layouts.each_with_index.map do |layout, index|
        { layout: index, blocks: layout.fetch('blocks'), formats: layout.fetch('formats'),
          source_bytes_per_expert: source_bytes.fetch(index) }
      end,
      fixed_l1_arena_bytes: fixed_l1_bytes,
      comparison_block_weighted_allocation: baseline,
      optimized_allocation: optimized,
      cold_start_decode: cold_decode,
      delta_vs_comparison: {
        source_demand_bytes: baseline.fetch(:source_demand_bytes) - optimized.fetch(:source_demand_bytes),
        source_demand_reduction_fraction: fraction(baseline.fetch(:source_demand_bytes) - optimized.fetch(:source_demand_bytes),
                                                    baseline.fetch(:source_demand_bytes)),
        source_misses: baseline.fetch(:source_misses) - optimized.fetch(:source_misses)
      },
      limitations: [
        'paired 128-output trace only; result is exploratory and not a context-general cache policy',
        'source-demand bytes use exact per-layout quantized payload size per miss, but exclude page-alignment, read-ahead, retry, and physical-I/O amplification',
        'decode scoring replays the same request prefill before decode; L2 state resets between request IDs in this projection',
        'trace pool_init arena_bytes is used to map each routed block to the unique matching layout row',
        'the byte cap comes from an arithmetic memory projection; it is not live memory approval or a measured 8k-context limit',
        'no SSD, staging, GPU repack, deadline, predictor quality, or throughput cost is modeled'
      ]
    }
  rescue JSON::ParserError, KeyError, ArgumentError, RuntimeError, SystemCallError,
         IQ3TraceValidate::InvalidTrace, IQ3TwoTierReplay::ReplayError => e
    raise OptimizationError, e.message
  end

  def source_expert_bytes(layout, data)
    geometry = data.fetch('geometry')
    formats = data.fetch('quant_formats')
    rows = [geometry.fetch('expert_intermediate_size'), geometry.fetch('expert_intermediate_size'),
            geometry.fetch('hidden_size')]
    columns = [geometry.fetch('hidden_size'), geometry.fetch('hidden_size'),
               geometry.fetch('expert_intermediate_size')]
    formats_for_layout = layout.fetch('formats')
    raise OptimizationError, 'layout must name three projection formats' unless formats_for_layout.length == 3
    total = 3.times.sum do |projection|
      format = formats.fetch(formats_for_layout.fetch(projection).to_s)
      block_elements = format.fetch('block_elements')
      block_bytes = format.fetch('block_bytes')
      unless block_elements.is_a?(Integer) && block_elements.positive? && block_bytes.is_a?(Integer) && block_bytes.positive?
        raise OptimizationError, 'quant format block dimensions must be positive integers'
      end
      width = columns.fetch(projection)
      raise OptimizationError, 'projection columns must be divisible by quant block_elements' unless (width % block_elements).zero?
      rows.fetch(projection) * (width / block_elements) * block_bytes
    end
    raise OptimizationError, 'source expert byte size must be positive' unless total.positive?
    total
  end

  def parse_block_layout(path, data)
    layouts = data.fetch('layouts')
    geometry = data.fetch('geometry')
    by_arena_bytes = Hash.new { |hash, key| hash[key] = [] }
    layouts.each_with_index do |layout, index|
      by_arena_bytes[layout.fetch('status_arena_bytes_per_block')] << index
    end
    ambiguous = by_arena_bytes.select { |_bytes, candidates| candidates.length != 1 }
    raise OptimizationError, 'per-block status arena bytes do not uniquely identify layouts' unless ambiguous.empty?

    mapping = {}
    with_input(path) do |input|
      input.each_line.with_index(1) do |line, line_number|
        row = JSON.parse(line)
        next unless row['type'] == 'event' && row['kind'] == 'pool_init'
        arena = row['arena_bytes']
        candidates = by_arena_bytes[arena]
        raise OptimizationError, "#{path}:#{line_number}: pool_init arena_bytes #{arena.inspect} does not match a layout" unless candidates&.length == 1
        unless row['slots'] == geometry.fetch('current_slots_per_block')
          raise OptimizationError, "#{path}:#{line_number}: pool_init slots do not match layout inputs"
        end
        blocks = row['blocks']
        unless blocks.is_a?(Array) && !blocks.empty? && blocks.all? { |block| block.is_a?(Integer) && block >= 0 }
          raise OptimizationError, "#{path}:#{line_number}: pool_init blocks must be non-empty non-negative integers"
        end
        raise OptimizationError, "#{path}:#{line_number}: duplicate block in pool_init" unless blocks.uniq.length == blocks.length
        blocks.each do |block|
          raise OptimizationError, "#{path}:#{line_number}: block #{block} has multiple pool_init records" if mapping.key?(block)
          mapping[block] = candidates.first
        end
      end
    end
    raise OptimizationError, "#{path}: no pool_init layout mappings found" if mapping.empty?
    expected_blocks = layouts.sum { |layout| layout.fetch('blocks') }
    raise OptimizationError, "layout inputs describe #{expected_blocks} blocks but trace maps #{mapping.length}" if mapping.length > expected_blocks
    mapping
  end

  def build_l1_miss_streams(accesses, block_layout, layout_count, l1_slots)
    streams = Hash.new { |hash, request| hash[request] = Array.new(layout_count) { [] } }
    l1_by_request_block = {}
    accesses.each do |access|
      layout = block_layout[access.block]
      raise OptimizationError, "route block #{access.block} has no pool_init layout mapping" if layout.nil?
      key = [access.block, access.expert]
      cache = (l1_by_request_block[[access.request, access.block]] ||= {})
      if cache.key?(key)
        cache.delete(key)
        cache[key] = true
        next
      end
      victim = cache.first&.first if cache.length >= l1_slots
      cache.delete(victim) if victim
      cache[key] = true
      streams[access.request][layout] << [key, victim, access.phase]
    end
    streams
  end

  def score_layout(request_streams, capacity, source_bytes, score_phase: 'decode')
    by_phase = Hash.new { |hash, phase| hash[phase] = { misses: 0, l2_hits: 0, source_demand_bytes: 0 } }
    request_streams.each_value do |events|
      cache = {}
      l1_residents = {}
      events.each do |key, victim, phase|
        phase ||= 'decode'
        if l1_residents.key?(key)
          raise OptimizationError, 'L1 miss stream referenced an expert that was still resident in L1'
        end
        if cache.key?(key)
          cache.delete(key)
          by_phase[phase][:l2_hits] += 1
        else
          by_phase[phase][:misses] += 1
          by_phase[phase][:source_demand_bytes] += source_bytes
        end
        if victim
          unless l1_residents.delete(victim)
            raise OptimizationError, 'L1 miss stream evicted an expert that was not resident in L1'
          end
          if capacity.positive?
            cache.delete(victim)
            cache[victim] = true
            cache.delete(cache.first[0]) while cache.length > capacity
          end
        end
        l1_residents[key] = true
        if cache.key?(key)
          raise OptimizationError, 'exclusive L1/L2 residency violated after promotion; stale-slot hit is unsafe'
        end
      end
    end
    scored = if score_phase == 'all'
               by_phase.values.each_with_object({ misses: 0, l2_hits: 0, source_demand_bytes: 0 }) do |values, total|
                 total.each_key { |key| total[key] += values.fetch(key) }
               end
             else
               by_phase[score_phase]
             end
    scored.merge(by_phase: by_phase)
  end

  def score_allocation(allocation, streams, source_bytes, score_phase: 'decode')
    allocation.each_index.map do |index|
      request_streams = streams.transform_values { |by_layout| by_layout.fetch(index) }
      score_layout(request_streams, allocation.fetch(index), source_bytes.fetch(index), score_phase: score_phase)
    end
  end

  def arena_bytes(calculator, layout, slots, index)
    calculator.send(:arena_bytes, layout, slots)
  rescue NoMethodError => e
    raise OptimizationError, "exact layout sizing unavailable for layout #{index}: #{e.message}"
  end

  def profile_for(allocation, streams, source_bytes, calculator, layouts, l1_slots, fixed_l1_by_layout,
                  score_phase: 'decode')
    scores = score_allocation(allocation, streams, source_bytes, score_phase: score_phase)
    l2_bytes = allocation.each_with_index.sum do |slots, index|
      arena_bytes(calculator, layouts.fetch(index), l1_slots * layouts.fetch(index).fetch('blocks') + slots, index) -
        fixed_l1_by_layout.fetch(index)
    end
    arena_total = fixed_l1_by_layout.sum + l2_bytes
    {
      l2_slots_by_layout: allocation,
      l2_slots_total: allocation.sum,
      arena_bytes: arena_total,
      source_misses_by_layout: scores.map { |score| score.fetch(:misses) },
      l2_hits_by_layout: scores.map { |score| score.fetch(:l2_hits) },
      source_demand_bytes_by_layout: scores.map { |score| score.fetch(:source_demand_bytes) },
      prefill_source_misses_by_layout: scores.map { |score| score.fetch(:by_phase).fetch('prefill', { misses: 0 }).fetch(:misses) },
      prefill_l2_hits_by_layout: scores.map { |score| score.fetch(:by_phase).fetch('prefill', { l2_hits: 0 }).fetch(:l2_hits) },
      prefill_source_demand_bytes_by_layout: scores.map { |score| score.fetch(:by_phase).fetch('prefill', { source_demand_bytes: 0 }).fetch(:source_demand_bytes) },
      decode_source_misses_by_layout: scores.map { |score| score.fetch(:by_phase).fetch('decode', { misses: 0 }).fetch(:misses) },
      decode_l2_hits_by_layout: scores.map { |score| score.fetch(:by_phase).fetch('decode', { l2_hits: 0 }).fetch(:l2_hits) },
      decode_source_demand_bytes_by_layout: scores.map { |score| score.fetch(:by_phase).fetch('decode', { source_demand_bytes: 0 }).fetch(:source_demand_bytes) },
      source_misses: scores.sum { |score| score.fetch(:misses) },
      l2_hits: scores.sum { |score| score.fetch(:l2_hits) },
      source_demand_bytes: scores.sum { |score| score.fetch(:source_demand_bytes) }
    }
  end

  def build_options(streams, source_bytes, calculator, layouts, experts_per_block,
                    l1_slots, fixed_l1_by_layout, fixed_l1_total, budget, alignment)
    return layouts.each_index.map do |index|
      build_options_for_layout(streams, source_bytes, calculator, layouts, experts_per_block,
                               l1_slots, fixed_l1_by_layout, fixed_l1_total, budget, alignment, index)
    end unless Process.respond_to?(:fork) && layouts.length > 1

    Dir.mktmpdir('iq3-layout-cache-opt') do |directory|
      workers = layouts.each_index.map do |index|
        result_path = File.join(directory, "layout-#{index}.marshal")
        error_path = File.join(directory, "layout-#{index}.error")
        pid = Process.fork do
          begin
            value = build_options_for_layout(streams, source_bytes, calculator, layouts, experts_per_block,
                                             l1_slots, fixed_l1_by_layout, fixed_l1_total, budget,
                                             alignment, index)
            File.binwrite(result_path, Marshal.dump(value))
            exit! 0
          rescue Exception => error
            File.write(error_path, "#{error.class}: #{error.message}\n#{Array(error.backtrace).join("\n")}\n")
            exit! 1
          end
        end
        [index, pid, result_path, error_path]
      end
      workers.map do |index, pid, result_path, error_path|
        _waited_pid, status = Process.wait2(pid)
        unless status.success?
          detail = File.exist?(error_path) ? File.read(error_path) : "child exited #{status.exitstatus}"
          raise OptimizationError, "layout #{index} option search failed: #{detail}"
        end
        Marshal.load(File.binread(result_path))
      end
    end
  end

  def build_options_for_layout(streams, source_bytes, calculator, layouts, experts_per_block,
                               l1_slots, fixed_l1_by_layout, fixed_l1_total, budget, alignment, index)
    layout = layouts.fetch(index)
    blocks = layout.fetch('blocks')
    per_request = streams.transform_values { |by_layout| by_layout.fetch(index) }
    unique_victims = per_request.values.map do |events|
      events.map { |_key, victim, _phase| victim }.compact.uniq.length
    end.max || 0
    max_slots = [blocks * (experts_per_block - l1_slots), unique_victims].min
    base_slots = blocks * l1_slots
    base_bytes = fixed_l1_by_layout.fetch(index)
    max_k = max_fitting_layout_slots(calculator, layout, index, base_slots, max_slots,
                                     fixed_l1_total, base_bytes, budget)
    return [{ slots: 0, cost_units: 0, misses: 0, demand_bytes: 0 }] if per_request.values.all?(&:empty?)

    by_cost = {}
    (0..max_k).each do |slots|
      total_layout_bytes = arena_bytes(calculator, layout, base_slots + slots, index)
      delta = total_layout_bytes - base_bytes
      raise OptimizationError, "layout #{index} arena increment is not aligned" unless (delta % alignment).zero?
      score = score_layout(per_request, slots, source_bytes.fetch(index))
      option = { slots: slots, cost_units: delta / alignment,
                 misses: score.fetch(:misses), demand_bytes: score.fetch(:source_demand_bytes) }
      old = by_cost[option.fetch(:cost_units)]
      by_cost[option.fetch(:cost_units)] = option if better_option?(option, old)
    end
    best_demand = nil
    options = []
    by_cost.sort_by { |cost, _option| cost }.each do |_cost, option|
      demand = objective_value(option.fetch(:demand_bytes), option.fetch(:misses))
      next if !best_demand.nil? && demand >= best_demand
      best_demand = demand
      options << option
    end
    options
  end

  def max_fitting_layout_slots(calculator, layout, index, base_slots, max_slots,
                               fixed_l1_total, base_bytes, budget)
    low = 0
    high = max_slots
    while low < high
      middle = (low + high + 1) / 2
      total = fixed_l1_total - base_bytes + arena_bytes(calculator, layout, base_slots + middle, index)
      if total <= budget
        low = middle
      else
        high = middle - 1
      end
    end
    low
  end

  def optimize(options_by_layout, budget_units)
    frontier = [{ cost_units: 0, demand_bytes: 0, misses: 0, slots_total: 0, allocation: [] }]
    options_by_layout.each do |options|
      candidates = {}
      frontier.each do |state|
        options.each do |option|
          cost = state.fetch(:cost_units) + option.fetch(:cost_units)
          break if cost > budget_units
          candidate = {
            cost_units: cost,
            demand_bytes: state.fetch(:demand_bytes) + option.fetch(:demand_bytes),
            misses: state.fetch(:misses) + option.fetch(:misses),
            slots_total: state.fetch(:slots_total) + option.fetch(:slots),
            allocation: state.fetch(:allocation) + [option.fetch(:slots)]
          }
          old = candidates[cost]
          candidates[cost] = candidate if better_state?(candidate, old)
        end
      end
      raise OptimizationError, 'no feasible allocation fits the byte budget' if candidates.empty?
      best_metric = nil
      pruned = []
      candidates.sort_by { |cost, _state| cost }.each do |_cost, state|
        metric = objective_value(state.fetch(:demand_bytes), state.fetch(:misses))
        next if !best_metric.nil? && metric >= best_metric
        best_metric = metric
        pruned << state
      end
      frontier = pruned
    end
    frontier.min_by do |state|
      [objective_value(state.fetch(:demand_bytes), state.fetch(:misses)),
       state.fetch(:cost_units), state.fetch(:slots_total), state.fetch(:allocation)]
    end
  end

  def objective_value(demand_bytes, _misses)
    demand_bytes
  end

  def better_option?(candidate, current)
    return true unless current
    (candidate_key(candidate) <=> candidate_key(current)).negative?
  end

  def candidate_key(option)
    [objective_value(option.fetch(:demand_bytes), option.fetch(:misses)),
     option.fetch(:misses), option.fetch(:slots)]
  end

  def better_state?(candidate, current)
    return true unless current
    (state_key(candidate) <=> state_key(current)).negative?
  end

  def state_key(state)
    [objective_value(state.fetch(:demand_bytes), state.fetch(:misses)),
     state.fetch(:misses), state.fetch(:slots_total), state.fetch(:allocation)]
  end

  def distribute_by_blocks(total, layouts)
    blocks = layouts.sum { |layout| layout.fetch('blocks') }
    raise OptimizationError, 'layout block total must be positive' unless blocks.positive?
    parts = layouts.map do |layout|
      weighted = total * layout.fetch('blocks')
      { slots: weighted / blocks, remainder: weighted % blocks }
    end
    remaining = total - parts.sum { |part| part.fetch(:slots) }
    remaining.times do
      winner = parts.each_index.max_by { |index| [parts[index].fetch(:remainder), -index] }
      parts[winner][:slots] += 1
      parts[winner][:remainder] = 0
    end
    parts.map { |part| part.fetch(:slots) }
  end

  def resolve_budget(byte_budget, comparison_l2_slots, capacity_report)
    if byte_budget.nil?
      raise OptimizationError, 'memory capacity input is required when --byte-budget is omitted' unless capacity_report
      unless capacity_report['classification'] == 'memory_projection_only_live_profile_not_approved'
        raise OptimizationError, 'memory capacity input is not the expected projection-only report'
      end
      profile = capacity_report['maximum_profile']
      raise OptimizationError, 'memory capacity report has no feasible maximum profile' unless profile.is_a?(Hash)
      assumptions = capacity_report.fetch('assumptions')
      unless assumptions.fetch('assumed_prefill_release_bytes').zero? &&
             assumptions.fetch('assumed_other_physical_reclaim_bytes').zero?
        raise OptimizationError, 'default byte cap requires the conservative zero-release/zero-reclaim capacity report'
      end
      slots = comparison_l2_slots || profile.fetch('l2_slots')
      [profile.fetch('exact_arena_bytes'), 'memory-capacity maximum arithmetic-fit profile', slots]
    else
      [byte_budget, 'explicit caller-supplied total arena byte cap', comparison_l2_slots]
    end
  end

  def max_block_weighted_l2_slots_under_budget(calculator, layouts, fixed_l1_by_layout,
                                                l1_slots, experts_per_block, budget)
    total_blocks = layouts.sum { |layout| layout.fetch('blocks') }
    maximum = (experts_per_block - l1_slots) * total_blocks
    low = 0
    high = maximum
    while low < high
      middle = (low + high + 1) / 2
      allocation = distribute_by_blocks(middle, layouts)
      bytes = fixed_l1_by_layout.sum + allocation.each_with_index.sum do |slots, index|
        layout = layouts.fetch(index)
        arena_bytes(calculator, layout, l1_slots * layout.fetch('blocks') + slots, index) -
          fixed_l1_by_layout.fetch(index)
      end
      if bytes <= budget
        low = middle
      else
        high = middle - 1
      end
    end
    low
  end

  def select_accesses(accesses, block_layout, request, phase, prefill_seed: true)
    request_ids = accesses.map(&:request).uniq
    chosen = request == 'all' ? request_ids : request_ids.select { |id| id == request }
    raise OptimizationError, "request #{request.inspect} not found in slot trace" if chosen.empty?
    phases = if phase == 'all'
               nil
             elsif phase == 'decode' && prefill_seed
               %w[prefill decode]
             else
               [phase]
             end
    selected = accesses.select do |access|
      chosen.include?(access.request) && (phases.nil? || phases.include?(access.phase))
    end
    raise OptimizationError, "no route accesses found for phase #{phase.inspect}" if selected.empty?
    selected.each do |access|
      raise OptimizationError, "route block #{access.block} has no pool_init layout mapping" unless block_layout.key?(access.block)
    end
    selected
  end

  def validate_options!(byte_budget, comparison_l2_slots, l1_slots, request, phase)
    unless byte_budget.nil? || (byte_budget.is_a?(Integer) && byte_budget.positive?)
      raise OptimizationError, 'byte_budget must be a positive integer'
    end
    unless comparison_l2_slots.nil? || (comparison_l2_slots.is_a?(Integer) && comparison_l2_slots >= 0)
      raise OptimizationError, 'comparison_l2_slots must be a non-negative integer'
    end
    unless l1_slots.is_a?(Integer) && l1_slots.positive?
      raise OptimizationError, 'l1_slots_per_block must be a positive integer'
    end
    raise OptimizationError, 'request must be a non-empty id or "all"' unless request.is_a?(String) && !request.empty?
    raise OptimizationError, 'phase must be prefill, decode, or all' unless %w[prefill decode all].include?(phase)
  end

  def validate_alignment!(alignment)
    unless alignment.is_a?(Integer) && alignment.positive? && (alignment & (alignment - 1)).zero?
      raise OptimizationError, 'weight_alignment_bytes must be a positive power of two'
    end
  end

  def fraction(numerator, denominator)
    denominator.zero? ? nil : numerator.to_f / denominator
  end

  def with_input(path)
    if path.to_s.end_with?('.gz')
      Zlib::GzipReader.open(path) { |gzip| yield gzip }
    else
      File.open(path, 'rb') { |file| yield file }
    end
  end

  def main(argv)
    options = {
      slot_trace: DEFAULT_SLOT_TRACE,
      layout_inputs: IQ3LayoutBytes::DEFAULT_INPUT,
      memory_capacity: DEFAULT_MEMORY_CAPACITY,
      byte_budget: nil,
      comparison_l2_slots: nil,
      l1_slots_per_block: DEFAULT_L1_SLOTS_PER_BLOCK,
      request: 'all',
      phase: DEFAULT_PHASE
    }
    parser = OptionParser.new do |opts|
      opts.banner = 'Usage: iq3_layout_cache_optimizer.rb [slot-events.jsonl[.gz]] [options]'
      opts.on('--layout-inputs PATH', 'Exact layout geometry JSON') { |value| options[:layout_inputs] = value }
      opts.on('--memory-capacity PATH', 'T0.3f capacity projection used for default byte cap') { |value| options[:memory_capacity] = value }
      opts.on('--byte-budget BYTES', Integer, 'Total aligned expert arena cap, including fixed L1') { |value| options[:byte_budget] = value }
      opts.on('--comparison-l2-slots N', Integer, 'Block-weighted allocation to compare against') { |value| options[:comparison_l2_slots] = value }
      opts.on('--l1-slots N', Integer, 'Fixed L1 slots per block (default 60)') { |value| options[:l1_slots_per_block] = value }
      opts.on('--request ID', 'Request id or all') { |value| options[:request] = value }
      opts.on('--phase NAME', %w[prefill decode all], 'Phase to score') { |value| options[:phase] = value }
      opts.on('-h', '--help', 'Show help') { puts opts; exit 0 }
    end
    parser.parse!(argv)
    raise OptimizationError, parser.to_s unless argv.length <= 1
    options[:slot_trace] = argv.fetch(0) if argv.length == 1
    puts JSON.pretty_generate(run(**options))
  rescue OptionParser::ParseError, OptimizationError => e
    warn e.message
    exit 2
  end

  private_class_method :validate_options!, :validate_alignment!, :fraction, :with_input,
                       :candidate_key, :state_key, :objective_value,
                       :better_option?, :better_state?, :max_fitting_layout_slots
end

if $PROGRAM_NAME == __FILE__
  IQ3LayoutCacheOptimizer.main(ARGV)
end
