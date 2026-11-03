#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'optparse'
require 'zlib'
require_relative '../../splash-iq3-sustained-42-47tps/tools/iq3_layout_bytes'
require_relative '../../splash-iq3-sustained-42-47tps/tools/iq3_layout_cache_optimizer'

module T5EqualBytesReplay
  class Error < StandardError; end
  MINIMUM_LAYOUT_SLOTS = 512

  module_function

  # Histogram maps LRU reuse distance to occurrence count. Cold accesses are
  # separate because they miss at every finite capacity.
  def reuse_profile(sequence)
    last = {}
    tree = Fenwick.new(sequence.length)
    histogram = Hash.new(0)
    cold = 0
    sequence.each_with_index do |key, index|
      previous = last[key]
      if previous
        distance = tree.total - tree.prefix(previous + 1)
        histogram[distance] += 1
        tree.add(previous + 1, -1)
      else
        cold += 1
      end
      tree.add(index + 1, 1)
      last[key] = index
    end
    { cold: cold, reuse_distance: histogram }
  end

  def lru_misses(profile, slots)
    raise Error, 'slots must be a positive integer' unless slots.is_a?(Integer) && slots.positive?

    profile.fetch(:cold) + profile.fetch(:reuse_distance).sum do |distance, count|
      distance >= slots ? count : 0
    end
  end

  # Greedily spends the exact aligned arena budget on the best marginal
  # training-byte reduction per arena byte. This is explicitly a heuristic.
  def allocate(layouts:, training:, budget_bytes:)
    raise Error, 'budget must be a non-negative integer' unless budget_bytes.is_a?(Integer) && budget_bytes >= 0
    raise Error, 'at least one layout is required' if layouts.empty?
    ids = layouts.map { |layout| layout.fetch(:id) }
    raise Error, 'layout ids must be unique' unless ids.uniq.length == ids.length

    profiles = {}
    slots = {}
    layouts.each do |layout|
      id = layout.fetch(:id)
      min = layout.fetch(:min_slots)
      max = layout.fetch(:max_slots)
      source = layout.fetch(:source_bytes)
      raise Error, "layout #{id}: invalid slot range" unless min.is_a?(Integer) && max.is_a?(Integer) && min.positive? && max >= min
      raise Error, "layout #{id}: invalid source size" unless source.is_a?(Integer) && source.positive?
      raise Error, "layout #{id}: missing arena sizing function" unless layout.fetch(:arena_for_slots).respond_to?(:call)
      seq = training.fetch(id, [])
      profiles[id] = reuse_profile(seq)
      slots[id] = min
      arena_for(layout, min)
    end

    used = layouts.sum { |layout| arena_for(layout, slots.fetch(layout.fetch(:id))) }
    raise Error, "budget #{budget_bytes} is below the 512-slot floor #{used}" if used > budget_bytes

    loop do
      candidates = layouts.map do |layout|
        id = layout.fetch(:id)
        current = slots.fetch(id)
        next if current >= layout.fetch(:max_slots)

        next_bytes = arena_for(layout, current + 1) - arena_for(layout, current)
        next if next_bytes > budget_bytes - used

        gain = (lru_misses(profiles.fetch(id), current) - lru_misses(profiles.fetch(id), current + 1)) *
               layout.fetch(:source_bytes)
        [gain.to_f / next_bytes, next_bytes, id, gain]
      end.compact
      break if candidates.empty?

      _ratio, cost, id, _gain = candidates.max_by { |ratio, bytes, layout_id, _saving| [ratio, -bytes, -layout_id] }
      slots[id] += 1
      used += cost
    end

    training_misses = layouts.sum do |layout|
      id = layout.fetch(:id)
      lru_misses(profiles.fetch(id), slots.fetch(id)) * layout.fetch(:source_bytes)
    end
    {
      slots: slots,
      arena_bytes: used,
      budget_bytes: budget_bytes,
      unused_bytes: budget_bytes - used,
      training_source_miss_bytes: training_misses,
      classification: 'training-only greedy marginal heuristic; not an optimum'
    }
  end

  def replay_misses(events, capacities, seed: [])
    cache = Hash.new { |hash, id| hash[id] = {} }
    misses = Hash.new(0)
    seed.each { |event| touch(cache, capacities, event, nil) }
    events.each { |event| touch(cache, capacities, event, misses) }
    misses
  end

  def event_key(event)
    [event.fetch(:block), event.fetch(:expert)]
  end

  def validate_pool_record!(trace_pool, status_pool)
    unless trace_pool.fetch('pool') == status_pool.fetch('id')
      raise Error, "pool identity mismatch: trace #{trace_pool['pool'].inspect}, status #{status_pool['id'].inspect}"
    end
    %w[slots arena_bytes blocks].each do |field|
      unless trace_pool.fetch(field) == status_pool.fetch(field)
        raise Error, "pool #{trace_pool['id']}: trace/status #{field} mismatch"
      end
    end
    true
  end

  def run(trace_path:, status_path:, layout_path:, train_request: 1, heldout_request: 2, minimum_slots: 512)
    validate_minimum_slots!(minimum_slots)
    data = JSON.parse(File.read(layout_path))
    status = JSON.parse(File.read(status_path)).fetch('streamed_experts')
    calculator = IQ3LayoutBytes::Calculator.new(data)
    layout_data = data.fetch('layouts')
    pools = status.fetch('cache_pools')
    raise Error, 'pool count does not match layout count' unless pools.length == layout_data.length

    pool_layout = {}
    layouts = pools.map do |pool|
      index = layout_data.index do |layout|
        layout.fetch('formats') == pool.fetch('formats') && layout.fetch('blocks') == pool.fetch('blocks').length
      end
      raise Error, "pool #{pool.fetch('id')} does not map to one layout" if index.nil?
      raise Error, "duplicate pool layout #{index}" if pool_layout.value?(index)

      layout = layout_data.fetch(index)
      expected_arena = calculator.send(:arena_bytes, layout, pool.fetch('slots'))
      raise Error, "pool #{pool.fetch('id')} arena sizing mismatch" unless expected_arena == pool.fetch('arena_bytes')
      pool_layout[pool.fetch('id')] = index
      {
        id: index,
        blocks: pool.fetch('blocks'),
        source_bytes: IQ3LayoutCacheOptimizer.source_expert_bytes(layout, data),
        min_slots: minimum_slots,
        max_slots: pool.fetch('blocks').length * data.fetch('geometry').fetch('experts_per_block'),
        current_slots: pool.fetch('slots'),
        current_arena_bytes: pool.fetch('arena_bytes'),
        arena_for_slots: ->(slots) { calculator.send(:arena_bytes, layout, slots) }
      }
    end
    budget = layouts.sum { |layout| layout.fetch(:current_arena_bytes) }
    unless budget == status.fetch('arena_bytes')
      raise Error, "pool arena sum #{budget} does not match status arena #{status.fetch('arena_bytes')}"
    end
    current_slots = layouts.to_h { |layout| [layout.fetch(:id), layout.fetch(:current_slots)] }
    trace_pools = {}
    route_context = {}
    training = Hash.new { |hash, id| hash[id] = [] }
    heldout = Hash.new { |hash, id| hash[id] = [] }
    prefill = Hash.new { |hash, id| hash[id] = [] }
    pending_prefill = []
    live_misses = Hash.new(0)

    Zlib::GzipReader.open(trace_path) do |input|
      input.each_line.with_index(1) do |line, line_number|
        row = JSON.parse(line)
        next unless row['type'] == 'event'

        case row.fetch('kind')
        when 'pool_init'
          trace_pools[row.fetch('pool')] = row
        when 'route_begin'
          route_context[row.fetch('route')] = row.slice('request', 'phase', 'pool', 'block')
          if row.fetch('phase') == 'decode' && !pending_prefill.empty?
            prefill[row.fetch('request')].concat(pending_prefill)
            pending_prefill = []
          end
        when 'route_hit', 'route_miss'
          context = route_context[row.fetch('route')]
          next unless context

          pool_id = context.fetch('pool')
          layout_id = pool_layout.fetch(pool_id) { raise Error, "#{trace_path}:#{line_number}: unknown pool #{pool_id}" }
          event = { layout: layout_id, block: row.fetch('block'), expert: row.fetch('expert') }
          if context.fetch('phase') == 'prefill'
            pending_prefill << event
            next
          end
          next unless context.fetch('phase') == 'decode'

          request = context.fetch('request')
          next unless request == train_request || request == heldout_request
          destination = request == train_request ? training : heldout
          destination[layout_id] << event
          live_misses[layout_id] += 1 if request == heldout_request && row.fetch('kind') == 'route_miss'
        end
      end
    end

    raise Error, 'trace has no pool_init records' if trace_pools.empty?
    pools.each do |pool|
      trace_pool = trace_pools[pool.fetch('id')]
      raise Error, "trace missing pool #{pool.fetch('id')}" unless trace_pool
      validate_pool_record!(trace_pool, pool)
    end
    raise Error, "training request #{train_request} has no decode routes" if training.values.sum(&:length).zero?
    raise Error, "held-out request #{heldout_request} has no decode routes" if heldout.values.sum(&:length).zero?

    training.each { |id, events| events.unshift(*prefill.fetch(train_request, []).select { |event| event.fetch(:layout) == id }) }
    allocation = allocate(layouts: layouts, training: training, budget_bytes: budget)
    candidate_slots = allocation.fetch(:slots)
    current_events = events_in_layout_order(heldout)
    training_events = events_in_layout_order(training)
    heldout_prefill = events_in_layout_order(prefill.fetch(heldout_request, {}).group_by { |event| event.fetch(:layout) })
    warm_misses = replay_misses(current_events, candidate_slots, seed: training_events + heldout_prefill)
    cold_misses = replay_misses(current_events, candidate_slots, seed: heldout_prefill)
    source_by_layout = layouts.to_h { |layout| [layout.fetch(:id), layout.fetch(:source_bytes)] }
    bytes = lambda do |counts|
      counts.sum { |id, count| source_by_layout.fetch(id) * count }
    end

    {
      schema_version: 1,
      trace: File.expand_path(trace_path),
      status: File.expand_path(status_path),
      training_request: train_request,
      heldout_request: heldout_request,
      budget_bytes: budget,
      candidate: allocation,
      current_slots_by_layout: current_slots,
      candidate_warm_heldout_misses_by_layout: warm_misses,
      candidate_cold_heldout_misses_by_layout: cold_misses,
      live_heldout_route_misses_by_layout: live_misses,
      source_bytes_per_expert_by_layout: source_by_layout,
      heldout_source_miss_bytes: {
        live_route_miss_payload_proxy: bytes.call(live_misses),
        candidate_warm_lru: bytes.call(warm_misses),
        candidate_cold_lru: bytes.call(cold_misses)
      },
      limitations: [
        'candidate allocation is trained only from the selected training request and is a greedy heuristic, not an optimum',
        'route-miss payload is a source-byte proxy; a route miss may already be source-ready and is not physical SSD I/O',
        'candidate replay is LRU by layout and does not model leases, staging, deadlines, alignment amplification or read scheduling'
      ]
    }
  rescue JSON::ParserError, KeyError, ArgumentError, SystemCallError,
         IQ3LayoutCacheOptimizer::OptimizationError => error
    raise Error, error.message
  end

  def events_in_layout_order(by_layout)
    by_layout.keys.sort.flat_map { |id| by_layout.fetch(id) }
  end

  def validate_minimum_slots!(slots)
    unless slots.is_a?(Integer) && slots >= MINIMUM_LAYOUT_SLOTS
      raise Error, "minimum layout slots must be at least #{MINIMUM_LAYOUT_SLOTS}"
    end
    true
  end

  def arena_for(layout, slots)
    bytes = layout.fetch(:arena_for_slots).call(slots)
    raise Error, "layout #{layout.fetch(:id)} arena bytes must increase with slots" unless bytes.is_a?(Integer) && bytes.positive?
    bytes
  end

  def touch(cache, capacities, event, misses)
    id = event.fetch(:layout)
    capacity = capacities.fetch(id)
    raise Error, "layout #{id}: capacity must be a positive integer" unless capacity.is_a?(Integer) && capacity.positive?
    key = event_key(event)
    pool = cache[id]
    if pool.key?(key)
      pool.delete(key)
    else
      misses[id] += 1 if misses
      pool.shift if pool.length >= capacity
    end
    pool[key] = true
  end

  class Fenwick
    def initialize(size)
      @tree = Array.new(size + 1, 0)
    end

    def add(index, delta)
      while index < @tree.length
        @tree[index] += delta
        index += index & -index
      end
    end

    def prefix(index)
      sum = 0
      while index.positive?
        sum += @tree[index]
        index -= index & -index
      end
      sum
    end

    def total
      prefix(@tree.length - 1)
    end
  end
end

if $PROGRAM_NAME == __FILE__
  begin
    options = { train_request: 1, heldout_request: 2, minimum_slots: 512 }
    parser = OptionParser.new do |opts|
      opts.banner = 'Usage: t5_equal_bytes_replay.rb SLOTS.jsonl.gz STATUS.json LAYOUTS.json [options]'
      opts.on('--train-request ID', Integer) { |value| options[:train_request] = value }
      opts.on('--heldout-request ID', Integer) { |value| options[:heldout_request] = value }
      opts.on('--minimum-slots N', Integer) { |value| options[:minimum_slots] = value }
    end
    parser.parse!
    abort parser.to_s unless ARGV.length == 3
    puts JSON.pretty_generate(T5EqualBytesReplay.run(
      trace_path: ARGV.fetch(0), status_path: ARGV.fetch(1), layout_path: ARGV.fetch(2), **options
    ))
  rescue T5EqualBytesReplay::Error => error
    warn "t5_equal_bytes_replay: #{error.message}"
    exit 2
  end
end
