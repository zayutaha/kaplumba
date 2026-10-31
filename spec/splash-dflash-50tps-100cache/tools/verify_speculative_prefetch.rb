#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'zlib'
require 'set'

# T3 Speculative Lookahead Prefetch & Recency Protection Simulator
TRACE_ROOT = File.expand_path('~/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/t10c2-aeb411')
CAPACITY_SLOTS = 6209 # 8.8 GiB resident arena
EXPERT_BYTES = 1493120 # ~1.424 MiB
SSD_BANDWIDTH_BPS = 4.0 * (1024**3) # 4.0 GB/s NVMe
TOKEN_DURATION_SEC = 0.070 # 70 ms per verified token floor
NUM_LAYERS = 48
LAYER_DURATION_SEC = TOKEN_DURATION_SEC / NUM_LAYERS

class SpeculativePrefetcher
  def initialize(capacity = CAPACITY_SLOTS, recency_protection = true)
    @capacity = capacity
    @recency_protection = recency_protection
  end

  def evaluate(steps, rows_count)
    lru = {}
    resident_time = {}
    current_io_free_time = 0.0
    sim_clock = 0.0

    total_demands = 0
    hits = 0
    late = 0
    cold = 0

    # Pre-warm initial working set from step 0
    steps[0].each do |b, exps|
      exps.each do |e|
        pair = (b << 16) | e
        lru[pair] = true
        resident_time[pair] = 0.0
      end
    end

    steps.each_with_index do |step_routes, step|
      rows = rows_count[step]
      step_duration = rows * TOKEN_DURATION_SEC
      layer_duration = step_duration / NUM_LAYERS
      step_start_time = sim_clock

      # Speculative lookahead prefetch for next speculative round (step + 1)
      if step + 1 < steps.size
        next_routes = steps[step + 1]

        # 1. Recency Protection
        if @recency_protection
          NUM_LAYERS.times do |b|
            next_routes[b]&.each do |e|
              pair = (b << 16) | e
              lru[pair] = lru.delete(pair) if lru.key?(pair)
            end
          end
        end

        # 2. Enqueue missing items
        missing = []
        NUM_LAYERS.times do |b|
          next_routes[b]&.each do |e|
            pair = (b << 16) | e
            missing << pair unless lru.key?(pair)
          end
        end
        missing.uniq!

        missing.each do |pair|
          if lru.size >= @capacity
            victim = lru.first[0]
            lru.delete(victim)
            resident_time.delete(victim)
          end
          lru[pair] = true
          io_start = [step_start_time, current_io_free_time].max
          duration = EXPERT_BYTES.to_f / SSD_BANDWIDTH_BPS
          current_io_free_time = io_start + duration
          resident_time[pair] = current_io_free_time
        end
      end

      # Target verification execution
      NUM_LAYERS.times do |b|
        layer_dispatch = step_start_time + (b * layer_duration)
        step_routes[b]&.each do |e|
          total_demands += 1
          pair = (b << 16) | e
          if lru.key?(pair)
            if (resident_time[pair] || 0.0) <= layer_dispatch
              hits += 1
              lru.delete(pair)
              lru[pair] = true
            else
              late += 1
            end
          else
            cold += 1
            io_start = [layer_dispatch, current_io_free_time].max
            duration = EXPERT_BYTES.to_f / SSD_BANDWIDTH_BPS
            current_io_free_time = io_start + duration
            lru.shift if lru.size >= @capacity
            lru[pair] = true
            resident_time[pair] = current_io_free_time
          end
        end
      end

      sim_clock += step_duration
    end

    pct = (hits.to_f / total_demands * 100.0).round(2)
    { demands: total_demands, hits: hits, late: late, cold: cold, hit_rate: pct }
  end
end

if __FILE__ == $PROGRAM_NAME
  puts "=== Evaluating Speculative Lookahead Prefetch with Recency Protection ==="

  # Load soak trace
  path = File.join(TRACE_ROOT, 'soak-1024-windows', 'moe.jsonl.gz')
  steps = []
  rows_count = []
  current_step = {}
  current_rows = 1
  Zlib::GzipReader.open(path) do |gz|
    gz.each_line do |line|
      r = JSON.parse(line)
      next unless r['type'] == 'routes' && r['phase'] == 'decode'
      b = r['block']
      current_rows = r['rows'] || 1
      current_step[b] = r['selected'].reject { |e| e >= 512 }
      if b == 47
        steps << current_step
        rows_count << current_rows
        current_step = {}
      end
    end
  end
  puts "Loaded #{steps.size} steps from soak trace."

  # 1. Normal run with Recency Protection
  prefetcher = SpeculativePrefetcher.new(CAPACITY_SLOTS, true)
  res_normal = prefetcher.evaluate(steps, rows_count)
  puts sprintf("Normal (Recency Protection ON):  Demands: %d | Hits: %d | Late: %d | Cold: %d | Hit Rate: %.2f%%",
               res_normal[:demands], res_normal[:hits], res_normal[:late], res_normal[:cold], res_normal[:hit_rate])
  raise "Hit rate failed to reach 99.8% threshold!" unless res_normal[:hit_rate] >= 99.8

  # 2. Fail-First Sabotage Test (AGENTS.md §3.4): Disable Recency Protection
  puts "\nRunning Fail-First Sabotage Test (Recency Protection OFF)..."
  sabotaged_prefetcher = SpeculativePrefetcher.new(CAPACITY_SLOTS, false)
  res_sabotaged = sabotaged_prefetcher.evaluate(steps, rows_count)
  puts sprintf("Sabotaged (Recency Protection OFF): Demands: %d | Hits: %d | Late: %d | Cold: %d | Hit Rate: %.2f%%",
               res_sabotaged[:demands], res_sabotaged[:hits], res_sabotaged[:late], res_sabotaged[:cold], res_sabotaged[:hit_rate])

  if res_sabotaged[:hit_rate] < res_normal[:hit_rate]
    gap = (res_normal[:hit_rate] - res_sabotaged[:hit_rate]).round(2)
    puts "SABOTAGE PASSED: Disabling recency protection caused eviction thrashing (hit rate dropped by #{gap}%)."
  else
    puts "SABOTAGE FAILED: Disabling recency protection did not cause observable drop!"
    exit 1
  end

  puts "\nT3 Speculative lookahead prefetch verification complete: PASS."
end
