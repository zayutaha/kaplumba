#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'optparse'
require 'set'
require_relative '../inkling-joint-performance/replay_routes'

module InklingPolicyReplay
  PREFIX = InklingRouteReplay::PREFIX
  module_function

  def routes(lines, ledger)
    InklingRouteReplay.replay(lines, ledger, budget: 20_000_000_000, store: 1)
    lines.each_with_object([]) do |line, found|
      next unless line.start_with?(PREFIX)

      event = JSON.parse(line.sub(PREFIX, ''))
      found << event if event.fetch('store') == 1
    end
  end

  def slot_bytes(ledger, block, expert, field = 'prepared')
    ledger.fetch('blocks').fetch(block.to_s).fetch(field)
  end

  # Stage-aware global LRU, including all events before the scored window.
  def lru(events, ledger, budget, first:, last:)
    cache = {}
    bytes = 0
    stats = fresh_stats
    events.each do |event|
      break if event.fetch('sequence') > last

      keys = event.fetch('routed').map { |expert| [event.fetch('block'), expert] }
      stage_bytes = keys.sum { |block, expert| slot_bytes(ledger, block, expert) }
      raise ArgumentError, "stage #{event.fetch('sequence')} exceeds cache budget" if stage_bytes > budget

      hits, misses = keys.partition { |key| cache.key?(key) }
      hits.each { |key| cache[key] = cache.delete(key) }
      misses.each do |key|
        size = slot_bytes(ledger, *key)
        while bytes + size > budget
          victim = cache.keys.find { |candidate| !keys.include?(candidate) }
          raise ArgumentError, 'stage cannot fit while preserving its routed experts' unless victim

          bytes -= cache.delete(victim)
        end
        cache[key] = size
        bytes += size
      end
      record(stats, event, misses, ledger) if event.fetch('sequence').between?(first, last)
      stats[:peak_resident] = [stats[:peak_resident], bytes].max
    end
    stats.merge(budget: budget)
  end

  # Fixed per-block partitions keep one block's churn from evicting another.
  # A stage whose routed set exceeds its own partition is marked infeasible.
  def per_block_lru(events, ledger, budget, first:, last:)
    block_count = ledger.fetch('blocks').length
    quota = budget / block_count
    caches = Hash.new { |hash, block| hash[block] = {} }
    bytes = Hash.new(0)
    stats = fresh_stats
    events.each do |event|
      break if event.fetch('sequence') > last

      block = event.fetch('block')
      cache = caches[block]
      keys = event.fetch('routed').uniq
      stage_bytes = keys.sum { |expert| slot_bytes(ledger, block, expert) }
      if stage_bytes > quota
        stats[:infeasible_stages] += 1
        record(stats, event, keys, ledger) if event.fetch('sequence').between?(first, last)
        next
      end

      hits, misses = keys.partition { |expert| cache.key?(expert) }
      hits.each { |expert| cache[expert] = cache.delete(expert) }
      misses.each do |expert|
        size = slot_bytes(ledger, block, expert)
        while bytes[block] + size > quota
          victim = cache.keys.find { |candidate| !keys.include?(candidate) }
          raise ArgumentError, 'per-block stage cannot fit' unless victim

          bytes[block] -= cache.delete(victim)
        end
        cache[expert] = size
        bytes[block] += size
      end
      record(stats, event, misses, ledger) if event.fetch('sequence').between?(first, last)
      stats[:peak_resident] = [stats[:peak_resident], bytes.values.sum].max
    end
    stats.merge(budget: budget, per_block_quota: quota)
  end

  # Past-only hot pins selected by access frequency per prepared byte.
  def select_pins(events, ledger, budget, first:, last:)
    frequency = Hash.new(0)
    events.each do |event|
      next unless event.fetch('sequence').between?(first, last)

      event.fetch('routed').each { |expert| frequency[[event.fetch('block'), expert]] += 1 }
    end
    ranked = frequency.sort_by do |(block, expert), count|
      [-count.to_f / slot_bytes(ledger, block, expert), block, expert]
    end
    pins = {}
    bytes = 0
    ranked.each do |(block, expert), _count|
      size = slot_bytes(ledger, block, expert)
      next if bytes + size > budget

      pins[[block, expert]] = size
      bytes += size
    end
    [pins, bytes]
  end

  # Static pins alone: every unpinned route access is a miss. This is an
  # intentionally conservative comparator and has no dynamic-cache benefit.
  def pins_only(events, ledger, pins, first:, last:)
    stats = fresh_stats
    events.each do |event|
      next unless event.fetch('sequence').between?(first, last)

      misses = event.fetch('routed').reject { |expert| pins.key?([event.fetch('block'), expert]) }
      record(stats, event, misses, ledger)
    end
    stats
  end

  # Train on an earlier request, carry a normal LRU up to the boundary, then
  # reserve hot pins and keep the remaining dynamic cache. Pin reads are
  # reported separately; their completion time is not modeled.
  def pins_plus_lru(events, ledger, budget, pins, pin_bytes, train_last:, first:, last:)
    cache = {}
    bytes = 0
    dynamic_budget = budget - pin_bytes
    raise ArgumentError, 'pins exceed cache budget' if dynamic_budget.negative?

    stats = fresh_stats
    transitioned = false
    pin_load_packed_bytes = 0
    events.each do |event|
      sequence = event.fetch('sequence')
      break if sequence > last

      if !transitioned && sequence > train_last
        pins.each_key do |key|
          if cache.key?(key)
            bytes -= cache.delete(key)
          else
            pin_load_packed_bytes += slot_bytes(ledger, *key, 'packed')
          end
        end
        while bytes > dynamic_budget
          victim = cache.keys.first
          bytes -= cache.delete(victim)
        end
        transitioned = true
      end

      block = event.fetch('block')
      keys = event.fetch('routed').map { |expert| [block, expert] }
      pinned = transitioned ? keys.count { |key| pins.key?(key) } : 0
      dynamic_keys = transitioned ? keys.reject { |key| pins.key?(key) } : keys
      stage_bytes = keys.sum { |b, expert| slot_bytes(ledger, b, expert) }
      raise ArgumentError, "stage #{sequence} exceeds total budget" if stage_bytes > budget

      hits, misses = dynamic_keys.partition { |key| cache.key?(key) }
      hits.each { |key| cache[key] = cache.delete(key) }
      dynamic_stage_bytes = dynamic_keys.sum { |b, expert| slot_bytes(ledger, b, expert) }
      current_dynamic_budget = transitioned ? dynamic_budget : budget
      if dynamic_stage_bytes > current_dynamic_budget
        if sequence.between?(first, last)
          stats[:infeasible_stages] += 1
          record(stats, event, misses, ledger)
        end
        next
      end

      misses.each do |key|
        size = slot_bytes(ledger, *key)
        while bytes + size > current_dynamic_budget
          victim = cache.keys.find { |candidate| !dynamic_keys.include?(candidate) }
          raise ArgumentError, 'pinned LRU stage cannot fit' unless victim

          bytes -= cache.delete(victim)
        end
        cache[key] = size
        bytes += size
      end
      if sequence.between?(first, last)
        record(stats, event, misses, ledger)
        stats[:pinned_accesses] += pinned
      end
      resident = transitioned ? bytes + pin_bytes : bytes
      stats[:peak_resident] = [stats[:peak_resident], resident].max
    end
    stats.merge(budget: budget, pin_bytes: pin_bytes, dynamic_budget: dynamic_budget,
                pin_load_packed_bytes: pin_load_packed_bytes)
  end

  # Three-pass loop union is an oracle: it uses all three observed passes to
  # calculate the exact resident set needed to avoid loop reloads.
  def loop_union(events, ledger, first:, last:, rows:)
    loop_events = events.select do |event|
      event.fetch('sequence').between?(first, last) && event.fetch('phase') == 'prefill' &&
        event.fetch('rows') == rows && event.fetch('block').between?(6, 17)
    end
    raise ArgumentError, "expected 36 loop events for rows=#{rows}, found #{loop_events.length}" unless loop_events.length == 36

    passes = loop_events.each_slice(12).map do |pass|
      pass.to_h { |event| [event.fetch('block'), event.fetch('routed').to_set] }
    end
    union_bytes = 0
    repeated_bytes = 0
    all_three_bytes = 0
    (6..17).each do |block|
      sets = passes.map { |pass| pass.fetch(block) }
      union = sets.reduce(&:|)
      repeated = (sets[0] & sets[1]) | (sets[1] & sets[2]) | (sets[0] & sets[2])
      all_three = sets.reduce(&:&)
      union_bytes += union.sum { |expert| slot_bytes(ledger, block, expert) }
      repeated_bytes += repeated.sum { |expert| slot_bytes(ledger, block, expert) }
      all_three_bytes += all_three.sum { |expert| slot_bytes(ledger, block, expert) }
    end
    { rows: rows, passes: 3, union_prepared_bytes: union_bytes,
      experts_seen_in_two_or_more_passes_bytes: repeated_bytes,
      experts_seen_in_all_three_passes_bytes: all_three_bytes,
      oracle: true }
  end

  def fresh_stats
    { stages: 0, accesses: 0, misses: 0, pinned_accesses: 0, packed_miss_bytes: 0,
      infeasible_stages: 0, peak_resident: 0 }
  end

  def record(stats, event, misses, ledger)
    stats[:stages] += 1
    stats[:accesses] += event.fetch('routed').length
    stats[:misses] += misses.length
    stats[:packed_miss_bytes] += misses.sum { |expert| slot_bytes(ledger, event.fetch('block'), expert, 'packed') }
  end

  def report(trace_path, ledger_path, budget)
    lines = File.readlines(trace_path)
    ledger = JSON.parse(File.read(ledger_path))
    events = routes(lines, ledger)
    train = [1105, 5198]
    test = [5245, 10258]
    pins, pin_bytes = select_pins(events, ledger, budget, first: train[0], last: train[1])
    hybrid_pins, hybrid_pin_bytes = select_pins(events, ledger, 1_731_207_168,
                                                first: train[0], last: train[1])
    {
      trace: { store: 1, first_sequence: events.first.fetch('sequence'), last_sequence: events.last.fetch('sequence'),
               events: events.length },
      budget_bytes: budget,
      train_request: { name: '8k-prime-decode', first: train[0], last: train[1] },
      scored_request: { name: '8k-followup-decode', first: test[0], last: test[1] },
      policies: {
        per_block_equal_quota: per_block_lru(events, ledger, budget, first: test[0], last: test[1]),
        popularity_pins_only: pins_only(events, ledger, pins, first: test[0], last: test[1]).merge(
          pin_bytes: pin_bytes, pinned_slots: pins.length, training_range: train
        ),
        popularity_pins_plus_lru: pins_plus_lru(events, ledger, budget, hybrid_pins, hybrid_pin_bytes,
          train_last: train[1], first: test[0], last: test[1]),
        oracle_three_pass_prefill_8k: loop_union(events, ledger, first: 829, last: 874, rows: 8189),
        oracle_three_pass_prefill_16k_full_chunk: loop_union(events, ledger, first: 875, last: 1058, rows: 8192)
      }
    }
  end
end

if $PROGRAM_NAME == __FILE__
  options = { budget: 3_300_000_000,
              trace: 'spec/inkling-joint-performance/evidence/live-route-trace-20261130/routes.log',
              ledger: 'spec/inkling-joint-performance/inkling-expert-sizes.json' }
  OptionParser.new do |opts|
    opts.on('--budget BYTES', Integer) { |value| options[:budget] = value }
    opts.on('--trace PATH') { |value| options[:trace] = value }
    opts.on('--ledger PATH') { |value| options[:ledger] = value }
  end.parse!
  puts JSON.pretty_generate(InklingPolicyReplay.report(options[:trace], options[:ledger], options[:budget]))
end
