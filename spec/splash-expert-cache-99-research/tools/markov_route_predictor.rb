#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'zlib'
require 'set'

root = File.expand_path('~/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/t10c2-aeb411')
val_segments = %w[soak-1024-windows nearwindow-coding nearwindow-chat nearwindow-explanation]

# Build Markov transition matrix P(E_{l+1} | E_l) from training data
train_segments = %w[
  training-72-75 training-76-79 training-80-83
  training-84-87 training-88-91 training-92-95
  nearwindow-training-coding nearwindow-training-chat-explanation
]

puts "Building Markov transition matrix from training data..."
markov = Hash.new { |h, l| h[l] = Hash.new { |hh, e_curr| hh[e_curr] = Hash.new(0) } }

train_segments.each do |seg|
  trace_path = File.join(root, seg, 'moe.jsonl.gz')
  next unless File.exist?(trace_path)
  
  prev_layer_experts = nil
  prev_block = -1

  Zlib::GzipReader.open(trace_path) do |gz|
    gz.each_line do |line|
      r = JSON.parse(line)
      next unless r['type'] == 'routes' && r['phase'] == 'decode'
      block = r['block']
      selected = r['selected'].reject { |e| e >= 512 }
      
      if prev_layer_experts && block == prev_block + 1
        prev_layer_experts.each do |e1|
          selected.each do |e2|
            markov[prev_block][e1][e2] += 1
          end
        end
      end
      
      prev_layer_experts = selected
      prev_block = block
      if block == 47
        prev_layer_experts = nil
        prev_block = -1
      end
    end
  end
end

puts "Markov matrix built across 47 block transitions."

# Evaluate on Held-Out Validation Segments
puts "\n=== Evaluating Candidate Recall on Held-Out Validation Datasets ==="

recalls = Hash.new { |h, k| h[k] = Hash.new { |hh, kk| hh[kk] = { hits: 0, total: 0 } } }

val_segments.each do |seg|
  trace_path = File.join(root, seg, 'moe.jsonl.gz')
  next unless File.exist?(trace_path)

  # Track recent history per layer
  history_window = 32
  layer_history = Hash.new { |h, l| h[l] = [] }
  
  prev_selected = nil
  prev_block = -1

  Zlib::GzipReader.open(trace_path) do |gz|
    gz.each_line do |line|
      r = JSON.parse(line)
      next unless r['type'] == 'routes' && r['phase'] == 'decode'
      block = r['block']
      selected = r['selected'].reject { |e| e >= 512 }.uniq
      
      # Candidate source 1: Temporal Recurrence from past N tokens
      hist_candidates = layer_history[block].flatten.uniq

      # Candidate source 2: Markov transition from previous layer
      markov_candidates = []
      if prev_selected && block == prev_block + 1
        scores = Hash.new(0)
        prev_selected.each do |e1|
          markov[prev_block][e1].each do |e2, count|
            scores[e2] += count
          end
        end
        markov_candidates = scores.sort_by { |_, c| -c }.map(&:first)
      end

      # Ensemble candidates: rank by frequency in history, interleaved with Markov
      [16, 32, 64, 128].each do |top_k|
        # Union candidates prioritizing history + top Markov
        candidates = (hist_candidates + markov_candidates).uniq.first(top_k).to_set
        
        hit_count = selected.count { |e| candidates.include?(e) }
        recalls[top_k][seg][:hits] += hit_count
        recalls[top_k][seg][:total] += selected.size
      end

      # Update history
      layer_history[block].unshift(selected)
      layer_history[block].pop if layer_history[block].size > history_window

      prev_selected = selected
      prev_block = block
      if block == 47
        prev_selected = nil
        prev_block = -1
      end
    end
  end
end

[16, 32, 64, 128].each do |top_k|
  puts "\n--- Candidate Recall @ Top-#{top_k} Candidates ---"
  total_hits = 0
  total_demands = 0
  val_segments.each do |seg|
    stats = recalls[top_k][seg]
    next if stats[:total] == 0
    pct = (stats[:hits].to_f / stats[:total] * 100.0).round(2)
    puts sprintf("  %-25s : %6.2f%% (%d / %d)", seg, pct, stats[:hits], stats[:total])
    total_hits += stats[:hits]
    total_demands += stats[:total]
  end
  all_pct = (total_hits.to_f / total_demands * 100.0).round(2)
  puts sprintf("  %-25s : %6.2f%%", "OVERALL RECALL", all_pct)
end
