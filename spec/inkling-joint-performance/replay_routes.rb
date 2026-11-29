#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'optparse'

module InklingRouteReplay
  PREFIX = 'inkling_expert_route '
  PHASES = %w[prefill decode].freeze
  module_function

  def positive(value, label)
    raise ArgumentError, "invalid #{label}" unless value.is_a?(Integer) && value.positive?

    value
  end

  def ids(record, field, experts)
    value = record.fetch(field)
    unless value.is_a?(Array) && value.uniq == value &&
           value.all? { |id| id.is_a?(Integer) && id.between?(0, experts - 1) }
      raise ArgumentError, "invalid #{field} expert IDs"
    end

    value
  end

  def totals
    { stages: 0, accesses: 0, observed_misses: 0, estimated_misses: 0,
      observed_packed_bytes: 0, estimated_packed_bytes: 0,
      observed_stage_misses: Hash.new(0), estimated_stage_misses: Hash.new(0) }
  end

  def replay(lines, ledger, budget:, store: nil, first: 1, last: nil)
    positive(budget, 'residency budget')
    positive(first, 'first sequence')
    raise ArgumentError, 'last sequence precedes first' if last && last < first

    experts = positive(ledger.fetch('experts'), 'ledger expert count')
    blocks = ledger.fetch('blocks')
    phases = PHASES.to_h { |phase| [phase, totals] }
    cache = {}
    resident = 0
    peak = 0
    sequence = 0

    lines.each_with_index do |line, line_index|
      next unless line.start_with?(PREFIX)

      record = JSON.parse(line.delete_prefix(PREFIX))
      raise ArgumentError, "line #{line_index + 1}: route must be a JSON object" unless record.is_a?(Hash)
      event_store = positive(record.fetch('store'), 'store ID')
      store ||= event_store
      next unless event_store == store

      current = positive(record.fetch('sequence'), 'route sequence')
      unless current == sequence + 1
        raise ArgumentError, "line #{line_index + 1}: sequence #{current}, expected #{sequence + 1}"
      end

      sequence = current
      block = record.fetch('block')
      raise ArgumentError, 'invalid block index' unless block.is_a?(Integer) && block >= 0
      raise ArgumentError, 'expert count differs from ledger' unless record.fetch('experts') == experts

      positive(record.fetch('rows'), 'route row count')
      counts = phases.fetch(record.fetch('phase'))
      size = blocks.fetch(block.to_s)
      packed = positive(size.fetch('packed'), 'packed slot bytes')
      prepared = positive(size.fetch('prepared'), 'prepared slot bytes')
      routed = ids(record, 'routed', experts)
      observed = ids(record, 'missing', experts)
      unless routed.select { |id| observed.include?(id) } == observed
        raise ArgumentError, "sequence #{sequence}: missing IDs differ from the ordered route subset"
      end

      if routed.length * prepared > budget
        raise ArgumentError, "sequence #{sequence}: routed set requires #{routed.length * prepared} bytes, budget #{budget}"
      end

      # Refresh all hits before inserting misses. Every expert used by this
      # application must remain available, even if a miss precedes it in the route.
      hits, misses = routed.map { |expert| [block, expert] }.partition { |key| cache.key?(key) }
      hits.each { |key| cache[key] = cache.delete(key) }
      misses.each do |key|
        resident -= cache.shift.last while resident + prepared > budget
        cache[key] = prepared
        resident += prepared
      end
      peak = [peak, resident].max
      next if sequence < first

      counts[:stages] += 1
      counts[:accesses] += routed.length
      counts[:observed_misses] += observed.length
      counts[:estimated_misses] += misses.length
      counts[:observed_packed_bytes] += observed.length * packed
      counts[:estimated_packed_bytes] += misses.length * packed
      counts[:observed_stage_misses][observed.length] += 1
      counts[:estimated_stage_misses][misses.length] += 1
      break if sequence == last
    end

    raise ArgumentError, 'no scored route events' if sequence < first
    raise ArgumentError, "trace ended at sequence #{sequence}, expected #{last}" if last && sequence < last

    { store: store, first: first, last: last || sequence, residency_budget: budget,
      peak_prepared_residency: peak, phases: phases,
      scope: 'Streamed layers only. Empty-start stage-aware LRU and packed-byte proxies exclude staging, alignment, physical I/O and prefetch timing.' }
  end

  def cli(argv)
    options = {}
    parser = OptionParser.new do |o|
      o.banner = 'Usage: ruby replay_routes.rb --budget BYTES [options] < trace.log'
      o.on('--budget BYTES', Integer) { |value| options[:budget] = value }
      o.on('--store ID', Integer, 'Select a store (default: first in trace)') do |value|
        options[:store] = positive(value, 'store ID')
      end
      o.on('--first SEQUENCE', Integer) { |value| options[:first] = value }
      o.on('--last SEQUENCE', Integer) { |value| options[:last] = value }
      o.on('--ledger PATH') { |value| options[:ledger] = value }
    end
    parser.parse!(argv)
    raise ArgumentError, "unexpected arguments: #{argv.join(' ')}" unless argv.empty?
    raise OptionParser::MissingArgument, '--budget' unless options.key?(:budget)

    path = options.delete(:ledger) || File.join(__dir__, 'inkling-expert-sizes.json')
    puts JSON.pretty_generate(replay($stdin, JSON.parse(File.read(path)), **options))
    0
  rescue OptionParser::ParseError, ArgumentError, KeyError, JSON::ParserError, SystemCallError => error
    warn "replay_routes: #{error.message}"
    2
  end
end

exit(InklingRouteReplay.cli(ARGV)) if $PROGRAM_NAME == __FILE__
