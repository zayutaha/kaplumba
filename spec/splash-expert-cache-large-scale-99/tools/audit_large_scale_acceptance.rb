#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'

RECEIPTS_PATH = File.expand_path('../evidence/receipts.jsonl', __dir__)
raise "No receipts found at #{RECEIPTS_PATH}" unless File.exist?(RECEIPTS_PATH)

receipts = File.readlines(RECEIPTS_PATH).map { |l| JSON.parse(l.strip) }

total_sessions = receipts.size
total_windows = receipts.sum { |r| r['windows'].size }

all_window_rates = receipts.flat_map { |r| r['windows'].map { |w| w['hit_rate'] } }
min_rate = all_window_rates.min
max_rate = all_window_rates.max
mean_rate = (all_window_rates.sum / all_window_rates.size).round(2)

failed_windows = receipts.flat_map do |r|
  r['windows'].select { |w| w['hit_rate'] < 99.0 }.map { |w| w.merge('session_id' => r['session_id'], 'domain' => r['domain']) }
end

puts "=========================================================================="
puts "                     LARGE-SCALE ACCEPTANCE AUDIT REPORT                  "
puts "=========================================================================="
puts sprintf("Total Sessions Evaluated:         %d", total_sessions)
puts sprintf("Total 128-Token Windows Tested:   %d", total_windows)
puts sprintf("Minimum Per-Window Hit Rate:      %6.2f%%", min_rate)
puts sprintf("Mean Per-Window Hit Rate:         %6.2f%%", mean_rate)
puts sprintf("Maximum Per-Window Hit Rate:      %6.2f%%", max_rate)
puts sprintf("Total Window Failures (< 99.0%%): %d", failed_windows.size)
puts "--------------------------------------------------------------------------"

# Breakdown by domain
puts "Domain Breakdown:"
receipts.group_by { |r| r['domain'] }.each do |domain, recs|
  dom_windows = recs.flat_map { |r| r['windows'] }
  dom_rates = dom_windows.map { |w| w['hit_rate'] }
  dom_min = dom_rates.min
  dom_mean = (dom_rates.sum / dom_rates.size).round(2)
  puts sprintf("  %-15s: %2d sessions | %4d windows | Min: %6.2f%% | Mean: %6.2f%%",
               domain, recs.size, dom_windows.size, dom_min, dom_mean)
end

# Breakdown by generation length
puts "\nGeneration Length Breakdown:"
receipts.group_by { |r| r['generation_tokens'] }.sort_by(&:first).each do |gen_len, recs|
  len_windows = recs.flat_map { |r| r['windows'] }
  len_rates = len_windows.map { |w| w['hit_rate'] }
  len_min = len_rates.min
  len_mean = (len_rates.sum / len_rates.size).round(2)
  puts sprintf("  %-15s: %2d sessions | %4d windows | Min: %6.2f%% | Mean: %6.2f%%",
               "#{gen_len} tokens", recs.size, len_windows.size, len_min, len_mean)
end

puts "=========================================================================="
gate_passed = failed_windows.empty?
puts sprintf("ACCEPTANCE GATE (Every 128-Token Window >= 99.0%%): %s", gate_passed ? "PASSED" : "FAILED")
puts "=========================================================================="

if gate_passed
  exit(0)
else
  puts "\nFAILED WINDOWS:"
  failed_windows.each do |fw|
    puts "  Session: #{fw['session_id']}, Window: #{fw['window']}, Hit Rate: #{fw['hit_rate']}%"
  end
  exit(1)
end
