# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'tmpdir'
require 'fileutils'
require_relative '../tools/iq3_layout_cache_optimizer'

class Iq3LayoutCacheOptimizerTest < Minitest::Test
  def setup
    @tmp = Dir.mktmpdir('iq3-layout-cache-opt')
    @layout_path = File.join(@tmp, 'layouts.json')
    @trace_path = File.join(@tmp, 'routes.jsonl')
    @data = fixture_layouts
    File.write(@layout_path, JSON.pretty_generate(@data))
    write_trace(@trace_path, [[0, 0, [0, 1, 0]], [24, 1, [0, 1, 0]]])
    @calculator = IQ3LayoutBytes::Calculator.new(@data)
    @calculator.report
    @small_bytes = IQ3LayoutCacheOptimizer.source_expert_bytes(@data.fetch('layouts').fetch(0), @data)
    @large_bytes = IQ3LayoutCacheOptimizer.source_expert_bytes(@data.fetch('layouts').fetch(1), @data)
    @fixed_l1 = @data.fetch('layouts').sum do |layout|
      @calculator.send(:arena_bytes, layout, layout.fetch('blocks'))
    end
  end

  def teardown
    FileUtils.remove_entry(@tmp) if @tmp && File.exist?(@tmp)
  end

  def test_small_fixture_matches_brute_force_optimum_by_source_bytes
    small_slot = layout_delta(0, 1)
    large_slot = layout_delta(1, 1)
    budget = @fixed_l1 + [small_slot, large_slot].max
    result = optimize(byte_budget: budget, comparison_l2_slots: 0)
    allocation = result.fetch(:optimized_allocation).fetch(:l2_slots_by_layout)
    brute = brute_force_best(budget)

    assert_equal brute.fetch(:demand), result.fetch(:optimized_allocation).fetch(:source_demand_bytes)
    assert_equal [0, 1], allocation
    assert_operator @large_bytes, :>, @small_bytes
    assert_operator result.fetch(:optimized_allocation).fetch(:arena_bytes), :<=, budget
  end

  def test_alignment_and_exact_byte_cap_boundaries
    small_slot = layout_delta(0, 1)
    at_boundary = optimize(byte_budget: @fixed_l1 + small_slot, comparison_l2_slots: 0)
    below_boundary = optimize(byte_budget: @fixed_l1 + small_slot - 1, comparison_l2_slots: 0)

    assert_equal [1, 0], at_boundary.fetch(:optimized_allocation).fetch(:l2_slots_by_layout)
    assert_equal @fixed_l1 + small_slot, at_boundary.fetch(:optimized_allocation).fetch(:arena_bytes)
    assert_equal [0, 0], below_boundary.fetch(:optimized_allocation).fetch(:l2_slots_by_layout)
    assert_equal @fixed_l1, below_boundary.fetch(:optimized_allocation).fetch(:arena_bytes)
    assert_equal 0, at_boundary.fetch(:optimized_allocation).fetch(:arena_bytes) % 16_384
  end

  def test_zero_l2_capacity_keeps_only_the_fixed_l1_and_counts_source_bytes
    result = optimize(byte_budget: @fixed_l1, comparison_l2_slots: 0)
    allocation = result.fetch(:optimized_allocation)
    assert_equal [0, 0], allocation.fetch(:l2_slots_by_layout)
    assert_equal @fixed_l1, allocation.fetch(:arena_bytes)
    assert_equal [3 * @small_bytes, 3 * @large_bytes], allocation.fetch(:source_demand_bytes_by_layout)
    assert_equal 0, allocation.fetch(:l2_hits)
  end

  def test_layout_l2_capacity_does_not_leak_between_layouts
    streams, source_bytes = replay_inputs
    small_only = IQ3LayoutCacheOptimizer.score_allocation([1, 0], streams, source_bytes)
    large_only = IQ3LayoutCacheOptimizer.score_allocation([0, 1], streams, source_bytes)

    assert_equal [2, 3], small_only.map { |score| score.fetch(:misses) }
    assert_equal [3, 2], large_only.map { |score| score.fetch(:misses) }
    assert_equal [2 * @small_bytes, 3 * @large_bytes],
                 small_only.map { |score| score.fetch(:source_demand_bytes) }
    assert_equal [3 * @small_bytes, 2 * @large_bytes],
                 large_only.map { |score| score.fetch(:source_demand_bytes) }
  end

  def test_l2_hit_promotion_removes_the_key_before_it_becomes_l1_resident
    streams, source_bytes = replay_inputs
    # Capacity two lets a stale promoted key and the L1 victim coexist, so the
    # exclusivity assertion catches a missing removal before a later false hit.
    scores = IQ3LayoutCacheOptimizer.score_allocation([2, 0], streams, source_bytes)

    assert_equal 1, scores.fetch(0).fetch(:l2_hits)
    assert_equal 2, scores.fetch(0).fetch(:misses)
    assert_equal 0, scores.fetch(1).fetch(:l2_hits)
    assert_equal 3, scores.fetch(1).fetch(:misses)
  end

  def test_decode_replays_prefill_to_seed_warm_cache_and_reports_cold_control
    write_trace(@trace_path, [[0, 0, 'prefill', [0, 1]], [0, 0, 'decode', [0]]])
    accesses, = IQ3TwoTierReplay.parse_route_trace(@trace_path)
    mapping = IQ3LayoutCacheOptimizer.parse_block_layout(@trace_path, @data)
    warm = IQ3LayoutCacheOptimizer.select_accesses(accesses, mapping, 'all', 'decode', prefill_seed: true)
    cold = IQ3LayoutCacheOptimizer.select_accesses(accesses, mapping, 'all', 'decode', prefill_seed: false)
    warm_streams = IQ3LayoutCacheOptimizer.build_l1_miss_streams(warm, mapping, 2, 1)
    cold_streams = IQ3LayoutCacheOptimizer.build_l1_miss_streams(cold, mapping, 2, 1)

    warm_scores = IQ3LayoutCacheOptimizer.score_allocation([1, 0], warm_streams, [@small_bytes, @large_bytes])
    cold_scores = IQ3LayoutCacheOptimizer.score_allocation([1, 0], cold_streams, [@small_bytes, @large_bytes])

    assert_equal 1, warm_scores.fetch(0).fetch(:l2_hits)
    assert_equal 0, warm_scores.fetch(0).fetch(:misses)
    assert_equal 2, warm_scores.fetch(0).fetch(:by_phase).fetch('prefill').fetch(:misses)
    assert_equal 1, cold_scores.fetch(0).fetch(:misses)
    assert_equal 0, cold_scores.fetch(0).fetch(:l2_hits)

    result = IQ3LayoutCacheOptimizer.run(
      slot_trace: @trace_path, layout_inputs: @layout_path, memory_capacity: nil,
      byte_budget: @fixed_l1 + layout_delta(0, 1), comparison_l2_slots: 0,
      l1_slots_per_block: 1, phase: 'decode'
    )
    assert_equal 1, result.fetch(:optimized_allocation).fetch(:l2_hits)
    assert_equal @small_bytes, result.fetch(:cold_start_decode).fetch(:optimized_allocation)
                                                      .fetch(:source_demand_bytes)
  end

  def test_explicit_byte_budget_without_comparator_chooses_fitting_baseline
    budget = @fixed_l1 + layout_delta(0, 1)
    result = optimize(byte_budget: budget)

    assert_equal 1, result.fetch(:inputs).fetch(:comparison_l2_slots)
    assert_operator result.fetch(:comparison_block_weighted_allocation).fetch(:arena_bytes), :<=, budget
  end

  def test_explicit_comparator_that_exceeds_byte_budget_is_rejected
    budget = @fixed_l1 + layout_delta(0, 1)
    error = assert_raises(IQ3LayoutCacheOptimizer::OptimizationError) do
      optimize(byte_budget: budget, comparison_l2_slots: 2)
    end
    assert_match(/comparison allocation .* exceeds byte_budget/, error.message)
  end

  def test_missing_block_layout_mapping_and_incomplete_trace_are_rejected
    write_trace(@trace_path, [[47, 0, [0, 1, 0]]])
    error = assert_raises(IQ3LayoutCacheOptimizer::OptimizationError) do
      optimize(byte_budget: @fixed_l1, comparison_l2_slots: 0)
    end
    assert_match(/no pool_init layout mapping|route block 0 has no pool_init/, error.message)

    File.write(@trace_path, "{\"type\":\"begin\",\"version\":1,\"limit_bytes\":65536}\n")
    error = assert_raises(IQ3LayoutCacheOptimizer::OptimizationError) do
      optimize(byte_budget: @fixed_l1, comparison_l2_slots: 0)
    end
    assert_match(/no end marker/, error.message)
  end

  def test_ambiguous_layout_arena_mapping_is_rejected
    ambiguous = Marshal.load(Marshal.dump(@data))
    ambiguous.fetch('layouts')[1]['formats'] = [2, 2, 2]
    ambiguous.fetch('layouts')[1]['status_arena_bytes_per_block'] =
      ambiguous.fetch('layouts')[0].fetch('status_arena_bytes_per_block')
    ambiguous.fetch('geometry')['current_arena_bytes_from_status'] =
      ambiguous.fetch('layouts').sum do |layout|
        layout.fetch('blocks') * layout.fetch('status_arena_bytes_per_block')
      end
    File.write(@layout_path, JSON.pretty_generate(ambiguous))
    error = assert_raises(IQ3LayoutCacheOptimizer::OptimizationError) do
      optimize(byte_budget: @fixed_l1, comparison_l2_slots: 0)
    end
    assert_match(/uniquely identify/, error.message)
  end

  def test_bad_budgets_and_l1_boundaries_are_rejected
    [-1, 0, 1.5, '100'].each do |budget|
      error = assert_raises(IQ3LayoutCacheOptimizer::OptimizationError) do
        optimize(byte_budget: budget, comparison_l2_slots: 0)
      end
      assert_match(/byte_budget/, error.message)
    end
    error = assert_raises(IQ3LayoutCacheOptimizer::OptimizationError) do
      optimize(byte_budget: @fixed_l1, comparison_l2_slots: 0, l1_slots_per_block: 0)
    end
    assert_match(/l1_slots_per_block/, error.message)
    error = assert_raises(IQ3LayoutCacheOptimizer::OptimizationError) do
      optimize(byte_budget: @fixed_l1, comparison_l2_slots: 0, l1_slots_per_block: 5)
    end
    assert_match(/exceeds experts_per_block/, error.message)
  end

  private

  def optimize(**options)
    options[:l1_slots_per_block] = 1 unless options.key?(:l1_slots_per_block)
    IQ3LayoutCacheOptimizer.run(slot_trace: @trace_path, layout_inputs: @layout_path,
                                memory_capacity: nil, **options)
  end

  def fixture_layouts
    formats = {
      '1' => { 'name' => 'large', 'block_elements' => 4, 'block_bytes' => 8,
               'plane0_bytes' => 8, 'plane1_bytes' => 0, 'meta_bytes' => 1, 'meta_groups' => 1 },
      '2' => { 'name' => 'small', 'block_elements' => 4, 'block_bytes' => 2,
               'plane0_bytes' => 1, 'plane1_bytes' => 0, 'meta_bytes' => 1, 'meta_groups' => 32 }
    }
    layouts = [
      { 'formats' => [2, 2, 2], 'blocks' => 24 },
      { 'formats' => [1, 1, 1], 'blocks' => 24 }
    ]
    geometry = {
      'hidden_size' => 1024, 'expert_intermediate_size' => 1024, 'experts_per_block' => 4,
      'current_slots_per_block' => 1, 'weight_alignment_bytes' => 16_384,
      'current_arena_bytes_from_status' => 0, 'proxy_bytes_per_slot' => 2_100_000
    }
    # Build the status values from a throwaway calculator using the same exact
    # plane formula as the production sizing tool.
    provisional = { 'geometry' => geometry, 'quant_formats' => formats, 'layouts' => layouts,
                    'source_commit' => 'fixture', 'l2_profiles' => [], 'memory_projection' => {
                      'baseline_phys_footprint_bytes' => 0, 'baseline_arena_bytes' => 0,
                      'prefill_scratch_bytes' => 0, 'max_context_growth_estimate_bytes' => 0,
                      'os_cap_bytes' => 1, 'decode_plan_cap_bytes' => 1
                    } }
    layouts.each do |layout|
      layout['status_arena_bytes_per_block'] = arena_formula(layout, formats, geometry)
    end
    geometry['current_arena_bytes_from_status'] = layouts.sum do |layout|
      layout.fetch('blocks') * layout.fetch('status_arena_bytes_per_block')
    end
    provisional
  end

  def arena_formula(layout, formats, geometry)
    alignment = geometry.fetch('weight_alignment_bytes')
    rows = [geometry.fetch('expert_intermediate_size'), geometry.fetch('expert_intermediate_size'),
            geometry.fetch('hidden_size')]
    columns = [geometry.fetch('hidden_size'), geometry.fetch('hidden_size'),
               geometry.fetch('expert_intermediate_size')]
    3.times.sum do |projection|
      format = formats.fetch(layout.fetch('formats').fetch(projection).to_s)
      groups = columns.fetch(projection) / 32
      p0 = rows.fetch(projection) * groups * format.fetch('plane0_bytes')
      p1 = rows.fetch(projection) * groups * format.fetch('plane1_bytes')
      meta = rows.fetch(projection) * (groups / format.fetch('meta_groups')) * format.fetch('meta_bytes')
      [p0, p1, meta].sum { |bytes| (bytes + alignment - 1) & ~(alignment - 1) }
    end
  end

  def write_trace(path, blocks_and_routes)
    records = []
    [0, 24].each do |block|
      next unless blocks_and_routes.any? { |row| row[0] == block }
      layout_index = block.zero? ? 0 : 1
      arena = @data.fetch('layouts').fetch(layout_index).fetch('status_arena_bytes_per_block')
      records << { 'kind' => 'pool_init', 'pool' => layout_index, 'slots' => 1,
                   'arena_bytes' => arena, 'blocks' => [block] }
    end
    route_id = 0
    blocks_and_routes.each_with_index do |row, cycle|
      block = row.fetch(0)
      experts = row.length == 3 ? row.fetch(2) : row.fetch(3)
      phase = row.length == 3 ? 'decode' : row.fetch(2)
      route = route_id
      request = 'fixture'
      records << { 'kind' => 'route_begin', 'route' => route, 'request' => request,
                   'block' => block, 'cycle' => cycle, 'phase' => phase }
      experts.each do |expert|
        records << { 'kind' => 'route_hit', 'route' => route, 'request' => request,
                     'block' => block, 'cycle' => cycle, 'phase' => phase, 'expert' => expert }
      end
      records << { 'kind' => 'route_end', 'route' => route, 'request' => request,
                   'block' => block, 'cycle' => cycle, 'phase' => phase,
                   'demand_count' => experts.length }
      route_id += 1
    end
    rows = [{ 'type' => 'begin', 'version' => 1, 'limit_bytes' => 1_048_576 }] +
           records.map.with_index { |record, index| record.merge('type' => 'event', 'sequence' => index, 'timestamp_ns' => index + 1) } +
           [{ 'type' => 'end', 'events' => records.length, 'truncated' => false, 'dropped' => 0 }]
    File.write(path, rows.map { |row| JSON.generate(row) }.join("\n") + "\n")
  end

  def layout_delta(index, l2_slots)
    layout = @data.fetch('layouts').fetch(index)
    @calculator.send(:arena_bytes, layout, layout.fetch('blocks') + l2_slots) -
      @calculator.send(:arena_bytes, layout, layout.fetch('blocks'))
  end

  def replay_inputs
    accesses, = IQ3TwoTierReplay.parse_route_trace(@trace_path)
    mapping = IQ3LayoutCacheOptimizer.parse_block_layout(@trace_path, @data)
    selected = IQ3LayoutCacheOptimizer.select_accesses(accesses, mapping, 'all', 'decode')
    streams = IQ3LayoutCacheOptimizer.build_l1_miss_streams(selected, mapping, 2, 1)
    [streams, @data.fetch('layouts').map { |layout| IQ3LayoutCacheOptimizer.source_expert_bytes(layout, @data) }]
  end

  def brute_force_best(budget)
    streams, source_bytes = replay_inputs
    best = nil
    (0..8).each do |small|
      (0..8).each do |large|
        allocation = [small, large]
        bytes = @data.fetch('layouts').each_with_index.sum do |layout, index|
          @calculator.send(:arena_bytes, layout, layout.fetch('blocks') + allocation.fetch(index))
        end
        next if bytes > budget
        scores = IQ3LayoutCacheOptimizer.score_allocation(allocation, streams, source_bytes)
        demand = scores.sum { |score| score.fetch(:source_demand_bytes) }
        key = [demand, bytes, allocation.sum, allocation]
        best = { key: key, demand: demand, allocation: allocation } if best.nil? || (key <=> best.fetch(:key)).negative?
      end
    end
    best
  end
end
