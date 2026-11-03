#!/usr/bin/env ruby
# frozen_string_literal: true

# Size a per-layout slot table that the engine can actually accept.
#
# Two constraints the optimizer did not model:
#   * a layout with one block must hold every expert of that block (512), and
#   * `pool.slots` is a layout's *total* (its L1 and L2 share one arena).
#
# Order here is the engine's geometry order (block order), not the report's:
#   [9,9,2]x14 [12,12,43]x5 [12,12,2]x15 [9,9,43]x3 [7,7,2]x9 [7,7,43]x1 [1,1,2]x1
#
# Usage: ruby size_table.rb [TOTAL_BYTES]

require 'json'
require_relative '../../splash-iq3-sustained-42-47tps/tools/iq3_layout_bytes'

INPUT = File.expand_path('../../splash-iq3-sustained-42-47tps/evidence/t0.3-memory/layout-inputs.json', __dir__)
BLOCK_ORDER = [[9, 9, 2], [12, 12, 43], [12, 12, 2], [9, 9, 43], [7, 7, 2], [7, 7, 43], [1, 1, 2]].freeze
BUDGET = Integer(ARGV.fetch(0, '13187055616'))

data = JSON.parse(File.read(INPUT))
calculator = IQ3LayoutBytes::Calculator.new(data)
layouts = data.fetch('layouts').sort_by { |layout| BLOCK_ORDER.index(layout.fetch('formats')) }
raise 'layout order mismatch' unless layouts.map { |l| l.fetch('formats') } == BLOCK_ORDER

arena = ->(layout, slots) { calculator.send(:arena_bytes, layout, slots) }

table = Array.new(layouts.length, 0)
# `minimumStreamedSlots` settles at 512 for every layout at this shape
# (kCycleRows x expertsPerToken = 32 x 16), and a one-block layout needs all
# 512 anyway. The live error reports 512 as the floor.
layouts.each_index { |index| table[index] = 512 }

pinned_bytes = layouts.each_with_index.sum { |layout, index| arena.call(layout, table[index]) }
raise "pinned layouts exceed budget (#{pinned_bytes})" if pinned_bytes > BUDGET

streaming = layouts.each_index.select { |index| layouts[index].fetch('blocks') > 1 }
block_total = streaming.sum { |index| layouts[index].fetch('blocks') }
remaining = BUDGET - pinned_bytes

# Split the remaining bytes by block count, then convert each share to the
# most slots that fit in it. Leftover bytes go to the layouts with the most
# unspent share, once each.
shares = streaming.to_h do |index|
  [index, remaining * layouts[index].fetch('blocks') / block_total]
end
spent = 0
streaming.each do |index|
  layout = layouts[index]
  per_slot = arena.call(layout, 1) - arena.call(layout, 0)
  extra = shares[index] / per_slot
  table[index] += extra
  spent += arena.call(layout, extra)
end
leftover = remaining - spent
loop do
  progressed = false
  streaming.each do |index|
    per_slot = arena.call(layouts[index], 1) - arena.call(layouts[index], 0)
    next if per_slot > leftover
    table[index] += 1
    leftover -= per_slot
    progressed = true
  end
  break unless progressed
end

total = layouts.each_with_index.sum { |layout, index| arena.call(layout, table[index]) }
puts JSON.pretty_generate(
  'order' => layouts.map { |l| l.fetch('formats') },
  'blocks' => layouts.map { |l| l.fetch('blocks') },
  'slot_vector' => table,
  'comma' => table.join(','),
  'total_bytes' => total,
  'budget_bytes' => BUDGET,
  'slots' => table.sum,
  'pinned_bytes' => pinned_bytes,
  'per_layout_bytes' => layouts.each_with_index.map { |l, i| arena.call(l, table[i]) }
)
