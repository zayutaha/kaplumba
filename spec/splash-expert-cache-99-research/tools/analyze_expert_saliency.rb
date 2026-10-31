#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'zlib'
require 'set'

root = File.expand_path('~/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/t10c2-aeb411')
all_segments = Dir.children(root).select { |d| File.directory?(File.join(root, d)) && File.exist?(File.join(root, d, 'moe.jsonl.gz')) }.sort

puts "Found #{all_segments.size} segments with moe.jsonl.gz in #{root}"

total_decode_demands = 0
layer_expert_counts = Hash.new { |h, k| h[k] = Hash.new(0) }
train_layer_counts = Hash.new { |h, k| h[k] = Hash.new(0) }
val_layer_counts = Hash.new { |h, k| h[k] = Hash.new(0) }

window_stats = []

all_segments.each do |seg|
  is_val = seg.start_with?('val') || seg.start_with?('nearwindow-c') || seg.start_with?('nearwindow-e') || seg.start_with?('soak')
  trace_path = File.join(root, seg, 'moe.jsonl.gz')
  
  seen_in_window = Hash.new { |h, k| h[k] = Set.new }
  window_tokens = 0
  window_idx = 0
  window_demands = 0
  window_first_seen = 0
  
  Zlib::GzipReader.open(trace_path) do |gz|
    gz.each_line do |line|
      r = JSON.parse(line)
      next unless r['type'] == 'routes' && r['phase'] == 'decode'
      block = r['block']
      selected = r['selected']
      
      selected.each do |exp|
        next if exp >= 512
        total_decode_demands += 1
        window_demands += 1
        layer_expert_counts[block][exp] += 1
        if is_val
          val_layer_counts[block][exp] += 1
        else
          train_layer_counts[block][exp] += 1
        end
        
        pair = (block << 16) | exp
        if !seen_in_window[window_idx].include?(pair)
          seen_in_window[window_idx].add(pair)
          window_first_seen += 1
        end
      end
      
      # Step token boundary (block 47 indicates completion of 1 token step)
      if block == 47
        window_tokens += 1
        if window_tokens == 128
          window_stats << {
            segment: seg,
            window: window_idx,
            tokens: window_tokens,
            demands: window_demands,
            unique_experts: seen_in_window[window_idx].size,
            cold_fraction: (window_first_seen.to_f / window_demands * 100.0).round(2)
          }
          window_idx += 1
          window_tokens = 0
          window_demands = 0
          window_first_seen = 0
        end
      end
    end
  end
  if window_tokens > 0
    window_stats << {
      segment: seg,
      window: window_idx,
      tokens: window_tokens,
      demands: window_demands,
      unique_experts: seen_in_window[window_idx].size,
      cold_fraction: (window_first_seen.to_f / window_demands * 100.0).round(2)
    }
  end
end

puts "\nTotal decode expert demands across all segments: #{total_decode_demands}"
puts "Total 128-token windows analyzed: #{window_stats.size}"

puts "\n=== Overall Cumulative Saliency Mass Across 48 Layers ==="
[16, 32, 64, 96, 128, 192, 256].each do |k|
  mass = 0
  48.times do |b|
    sorted = layer_expert_counts[b].values.sort.reverse
    mass += sorted.first(k).sum
  end
  pct = (mass.to_f / total_decode_demands * 100.0).round(2)
  slots_needed = k * 48
  puts sprintf("Top-%-3d experts/layer (%4d slots): %6.2f%% of all decode demands", k, slots_needed, pct)
end

puts "\n=== Train vs Validation Saliency Rank Stability ==="
# Measure Jaccard similarity and Spearman rank correlation of top-K experts per layer between Train and Val
overlaps = Hash.new { |h, k| h[k] = [] }
48.times do |b|
  [32, 64, 128].each do |k|
    train_top = train_layer_counts[b].sort_by { |_, c| -c }.first(k).map(&:first).to_set
    val_top = val_layer_counts[b].sort_by { |_, c| -c }.first(k).map(&:first).to_set
    intersection = (train_top & val_top).size
    overlaps[k] << (intersection.to_f / k * 100.0)
  end
end
[32, 64, 128].each do |k|
  avg_overlap = (overlaps[k].sum / overlaps[k].size).round(2)
  min_overlap = overlaps[k].min.round(2)
  max_overlap = overlaps[k].max.round(2)
  puts "Top-#{k} expert set overlap between Train and Val: mean #{avg_overlap}%, min #{min_overlap}%, max #{max_overlap}%"
end

puts "\n=== Window Working Set Size & Cold Demand Summary ==="
working_sets = window_stats.select { |w| w[:tokens] == 128 }.map { |w| w[:unique_experts] }
cold_fracs = window_stats.select { |w| w[:tokens] == 128 }.map { |w| w[:cold_fraction] }
puts "Unique experts per 128-token window: min #{working_sets.min}, mean #{(working_sets.sum.to_f / working_sets.size).round(1)}, max #{working_sets.max} (out of 24,576)"
puts "Cold demands (first touch in window): min #{cold_fracs.min}%, mean #{(cold_fracs.sum.to_f / cold_fracs.size).round(2)}%, max #{cold_fracs.max}%"
puts "Recurring demands (repeat touch in window): mean #{(100.0 - cold_fracs.sum.to_f / cold_fracs.size).round(2)}%"
