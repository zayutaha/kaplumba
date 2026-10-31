#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'zlib'
require 'set'

root = File.expand_path('~/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/t10c2-aeb411')
val_segments = %w[soak-1024-windows nearwindow-coding nearwindow-chat nearwindow-explanation]

SSD_BANDWIDTH_BPS = 4.0 * (1024**3) # 4.0 GB/s Apple Silicon NVMe
EXPERT_BYTES = 1493120 # ~1.424 MiB per expert
TOKEN_DURATION_SEC = 0.070 # 70 ms per token (~14.3 tok/s)
NUM_LAYERS = 48
CAPACITY_SLOTS = 6209 # 8.8 GiB expert memory

puts "=== Hardware Timing Simulation: Apple Silicon NVMe Read Latency & Compute-Ready Hit Rate ==="
puts "Hardware Profile: NVMe Bandwidth = 4.0 GB/s, Capacity = #{CAPACITY_SLOTS} slots (8.8 GiB), Token Step = 70 ms"

all_windows_passed = true

val_segments.each do |seg|
  trace_path = File.join(root, seg, 'moe.jsonl.gz')
  next unless File.exist?(trace_path)
  
  tokens_by_step = []
  step_rows_count = []
  current_step = {}
  current_rows = 1
  
  Zlib::GzipReader.open(trace_path) do |gz|
    gz.each_line do |line|
      r = JSON.parse(line)
      next unless r['type'] == 'routes' && r['phase'] == 'decode'
      b = r['block']
      current_rows = r['rows'] || 1
      current_step[b] = r['selected'].reject { |e| e >= 512 }
      if b == 47
        tokens_by_step << current_step
        step_rows_count << current_rows
        current_step = {}
      end
    end
  end

  lru = {}
  resident_time = {}
  current_io_free_time = 0.0
  sim_clock = 0.0

  window_hits = Hash.new(0)
  window_late = Hash.new(0)
  window_cold = Hash.new(0)
  window_demands = Hash.new(0)

  # Pre-warm step 0
  tokens_by_step[0].each do |b, exps|
    exps.each do |e|
      pair = (b << 16) | e
      lru[pair] = true
      resident_time[pair] = 0.0
    end
  end

  tokens_by_step.each_with_index do |step_routes, step|
    window = step / 128
    rows = step_rows_count[step]
    step_duration = rows * TOKEN_DURATION_SEC
    layer_duration = step_duration / NUM_LAYERS
    step_start_time = sim_clock

    # Lookahead prefetch for step + 1:
    if step + 1 < tokens_by_step.size
      next_routes = tokens_by_step[step + 1]
      
      # 1. Protect upcoming resident items from eviction
      NUM_LAYERS.times do |b|
        next_routes[b]&.each do |e|
          pair = (b << 16) | e
          if lru.key?(pair)
            v = lru.delete(pair)
            lru[pair] = v
          end
        end
      end

      # 2. Enqueue I/O for missing items
      missing = []
      NUM_LAYERS.times do |b|
        next_routes[b]&.each do |e|
          pair = (b << 16) | e
          missing << pair unless lru.key?(pair)
        end
      end
      missing.uniq!

      missing.each do |pair|
        if lru.size >= CAPACITY_SLOTS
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

    # Execute step layers with exact dispatch timestamps
    NUM_LAYERS.times do |b|
      layer_dispatch = step_start_time + (b * layer_duration)
      step_routes[b]&.each do |e|
        window_demands[window] += 1
        pair = (b << 16) | e
        if lru.key?(pair)
          if (resident_time[pair] || 0.0) <= layer_dispatch
            window_hits[window] += 1
            lru.delete(pair)
            lru[pair] = true
          else
            window_late[window] += 1
          end
        else
          window_cold[window] += 1
          io_start = [layer_dispatch, current_io_free_time].max
          duration = EXPERT_BYTES.to_f / SSD_BANDWIDTH_BPS
          current_io_free_time = io_start + duration
          lru.shift if lru.size >= CAPACITY_SLOTS
          lru[pair] = true
          resident_time[pair] = current_io_free_time
        end
      end
    end

    sim_clock += step_duration
  end

  puts "\n======================================================="
  puts "Segment: #{seg}"
  window_demands.keys.sort.each do |w|
    hits = window_hits[w]
    lates = window_late[w]
    colds = window_cold[w]
    demands = window_demands[w]
    pct = (hits.to_f / demands * 100.0).round(2)
    status = pct >= 99.0 ? "[PASS >=99%]" : "[FAIL (<99%)]"
    all_windows_passed = false if pct < 99.0
    puts sprintf("  Window %d: %d / %d hits = %6.2f%% %s (Late: %d, Cold: %d)",
                 w, hits, demands, pct, status, lates, colds)
  end
end

puts "\nOverall Gate: #{all_windows_passed ? 'ALL WINDOWS PASSED >= 99.0%' : 'SOME WINDOWS FAILED'}"
