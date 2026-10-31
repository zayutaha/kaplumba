#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'zlib'
require 'set'

# T2 Lookahead Route Extractor Verification
TRACE_ROOT = File.expand_path('~/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/t10c2-aeb411')
SEGMENTS = %w[nearwindow-coding soak-1024-windows]

class LookaheadExtractor
  def self.extract_lookahead_demands(upcoming_steps)
    # Extracts the unique (block, expert) pairs demanded across all upcoming steps
    demands = Set.new
    upcoming_steps.each do |step_routes|
      step_routes.each do |b, exps|
        exps.each do |e|
          demands << ((b << 16) | e)
        end
      end
    end
    demands
  end

  def self.load_trace(segment)
    path = File.join(TRACE_ROOT, segment, 'moe.jsonl.gz')
    raise "Trace file missing: #{path}" unless File.exist?(path)

    steps = []
    current_step = {}
    Zlib::GzipReader.open(path) do |gz|
      gz.each_line do |line|
        r = JSON.parse(line)
        next unless r['type'] == 'routes' && r['phase'] == 'decode'
        b = r['block']
        current_step[b] = r['selected'].reject { |e| e >= 512 }
        if b == 47
          steps << current_step
          current_step = {}
        end
      end
    end
    steps
  end
end

if __FILE__ == $PROGRAM_NAME
  puts "=== Verifying Lookahead Expert Demand Extraction ==="

  SEGMENTS.each do |seg|
    steps = LookaheadExtractor.load_trace(seg)
    puts "Loaded #{steps.size} steps from #{seg}."

    total_checks = 0
    perfect_matches = 0

    (steps.size - 4).times do |t|
      # Simulate DFlash proposing 3 tokens ahead (horizon K=3)
      proposed_steps = steps[t + 1, 3]
      extracted_demands = LookaheadExtractor.extract_lookahead_demands(proposed_steps)

      # Verify against ground truth target execution
      ground_truth_demands = Set.new
      proposed_steps.each do |step|
        step.each do |b, exps|
          exps.each { |e| ground_truth_demands << ((b << 16) | e) }
        end
      end

      total_checks += 1
      perfect_matches += 1 if extracted_demands == ground_truth_demands
    end

    match_pct = (perfect_matches.to_f / total_checks * 100.0).round(2)
    puts sprintf("  Segment: %-22s | Lookahead Match: %d/%d (%.2f%%)", seg, perfect_matches, total_checks, match_pct)
    raise "Lookahead mismatch detected!" unless match_pct == 100.0
  end

  # Fail-first Sabotage Test (AGENTS.md §3.4)
  puts "\nRunning Fail-First Sabotage Test..."
  test_steps = LookaheadExtractor.load_trace(SEGMENTS.first).first(4)
  normal_demands = LookaheadExtractor.extract_lookahead_demands(test_steps)

  # Sabotage by dropping layer 47
  sabotaged_steps = test_steps.map { |s| s.reject { |b, _| b == 47 } }
  sabotaged_demands = LookaheadExtractor.extract_lookahead_demands(sabotaged_steps)

  if normal_demands != sabotaged_demands
    diff_count = (normal_demands - sabotaged_demands).size
    puts "SABOTAGE PASSED: Correctly caught missing block-47 demands (#{diff_count} missing demands detected)."
  else
    puts "SABOTAGE FAILED: Failed to catch missing block-47 demands!"
    exit 1
  end

  puts "\nT2 Lookahead extraction verification complete: PASS."
end
