#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'zlib'
require 'set'

root = File.expand_path('~/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/t10c2-aeb411')

# 1. Compute training saliency across the 6 training sets
train_segments = %w[
  training-72-75 training-76-79 training-80-83
  training-84-87 training-88-91 training-92-95
  nearwindow-training-coding nearwindow-training-chat-explanation
]

train_saliency = Hash.new { |h, l| h[l] = Hash.new(0) }
train_segments.each do |seg|
  trace_path = File.join(root, seg, 'moe.jsonl.gz')
  next unless File.exist?(trace_path)
  Zlib::GzipReader.open(trace_path) do |gz|
    gz.each_line do |line|
      r = JSON.parse(line)
      next unless r['type'] == 'routes' && r['phase'] == 'decode'
      block = r['block']
      r['selected'].each do |exp|
        next if exp >= 512
        train_saliency[block][exp] += 1
      end
    end
  end
end

puts "Computed offline training saliency across 48 layers."

def simulate_segment(trace_path, capacity, pinned_per_layer, lookahead_k, train_saliency)
  tokens_by_step = [] # array of 48-element arrays: tokens_by_step[step][block] = [exp1, exp2, ...]
  
  current_step_routes = {}
  Zlib::GzipReader.open(trace_path) do |gz|
    gz.each_line do |line|
      r = JSON.parse(line)
      next unless r['type'] == 'routes' && r['phase'] == 'decode'
      block = r['block']
      selected = r['selected'].reject { |e| e >= 512 }
      current_step_routes[block] = selected
      if block == 47
        tokens_by_step << current_step_routes
        current_step_routes = {}
      end
    end
  end

  num_tokens = tokens_by_step.size
  num_windows = (num_tokens / 128.0).ceil

  # Arena setup
  # Pinned slots: pinned_per_layer * 48
  num_pinned = pinned_per_layer * 48
  dynamic_capacity = capacity - num_pinned
  raise "Capacity #{capacity} too small for #{num_pinned} pinned slots" if dynamic_capacity <= 0

  pinned_set = Set.new
  48.times do |b|
    top_experts = train_saliency[b].sort_by { |_, c| -c }.first(pinned_per_layer).map(&:first)
    top_experts.each do |exp|
      pinned_set.add((b << 16) | exp)
    end
  end

  # Dynamic cache: Ruby insertion-ordered Hash as O(1) LRU
  dynamic_lru = {}

  window_results = []
  window_hits = 0
  window_demands = 0

  num_tokens.times do |step|
    # Lookahead prefetch for step + 1 .. step + lookahead_k
    (1..lookahead_k).each do |la|
      target_step = step + la
      break if target_step >= num_tokens
      future_step = tokens_by_step[target_step]
      48.times do |b|
        future_step[b]&.each do |exp|
          pair = (b << 16) | exp
          next if pinned_set.include?(pair)
          if dynamic_lru.key?(pair)
            # Refresh recency
            val = dynamic_lru.delete(pair)
            dynamic_lru[pair] = val
          else
            # Evict if full
            if dynamic_lru.size >= dynamic_capacity
              dynamic_lru.shift # removes oldest
            end
            dynamic_lru[pair] = true
          end
        end
      end
    end

    # Now execute step
    current_step = tokens_by_step[step]
    48.times do |b|
      current_step[b]&.each do |exp|
        window_demands += 1
        pair = (b << 16) | exp
        if pinned_set.include?(pair)
          window_hits += 1
        elsif dynamic_lru.key?(pair)
          window_hits += 1
          # Refresh recency on demand
          val = dynamic_lru.delete(pair)
          dynamic_lru[pair] = val
        else
          # Cache miss! Load demand into dynamic LRU
          if dynamic_lru.size >= dynamic_capacity
            dynamic_lru.shift
          end
          dynamic_lru[pair] = true
        end
      end
    end

    if (step + 1) % 128 == 0 || (step + 1) == num_tokens
      w_idx = step / 128
      pct = (window_hits.to_f / window_demands * 100.0).round(2)
      window_results << { window: w_idx, hits: window_hits, demands: window_demands, hit_rate: pct }
      window_hits = 0
      window_demands = 0
    end
  end

  window_results
end

val_segments = %w[soak-1024-windows nearwindow-coding nearwindow-chat nearwindow-explanation]

puts "\n=== Evaluating Pre-Warming / Static Pinning + 1-Token Lookahead Prefetch ==="
puts "Configurations:"
puts "A: Capacity=5629 (8 GiB), Pinned=0/layer (0 slots), Lookahead=1"
puts "B: Capacity=5629 (8 GiB), Pinned=48/layer (2304 slots), Lookahead=1"
puts "C: Capacity=5629 (8 GiB), Pinned=64/layer (3072 slots), Lookahead=1"
puts "D: Capacity=6209 (8.8 GiB), Pinned=64/layer (3072 slots), Lookahead=1"
puts "E: Capacity=7000 (9.9 GiB), Pinned=64/layer (3072 slots), Lookahead=1"
puts "F: Capacity=7000 (9.9 GiB), Pinned=80/layer (3840 slots), Lookahead=1"

configs = [
  { name: 'A: cap=5629, pin=0',  cap: 5629, pin: 0,  la: 1 },
  { name: 'B: cap=5629, pin=48', cap: 5629, pin: 48, la: 1 },
  { name: 'C: cap=5629, pin=64', cap: 5629, pin: 64, la: 1 },
  { name: 'D: cap=6209, pin=64', cap: 6209, pin: 64, la: 1 },
  { name: 'E: cap=7000, pin=64', cap: 7000, pin: 64, la: 1 },
  { name: 'F: cap=7000, pin=80', cap: 7000, pin: 80, la: 1 },
]

val_segments.each do |seg|
  trace_path = File.join(root, seg, 'moe.jsonl.gz')
  next unless File.exist?(trace_path)
  puts "\n======================================================="
  puts "Segment: #{seg}"
  configs.each do |cfg|
    res = simulate_segment(trace_path, cfg[:cap], cfg[:pin], cfg[:la], train_saliency)
    summary = res.map { |r| "W#{r[:window]}: #{r[:hit_rate]}%" }.join(', ')
    all_hits = res.sum { |r| r[:hits] }
    all_demands = res.sum { |r| r[:demands] }
    total_pct = (all_hits.to_f / all_demands * 100.0).round(2)
    min_pct = res.map { |r| r[:hit_rate] }.min
    status = min_pct >= 99.0 ? "[PASS >=99%]" : "[FAIL (<99%)]"
    puts sprintf("%-22s -> Total: %6.2f%% | Min: %6.2f%% %s | %s", cfg[:name], total_pct, min_pct, status, summary)
  end
end
