#!/usr/bin/env ruby
# frozen_string_literal: true

# Offline causal replay for request-local previous-cycle route history.
#
# Input is JSONL with one {"type":"begin","version":1} record, then
# cycle_start, route, and cycle_end records, and a final {"type":"end"}.
# A route has request, cycle, layer, row, time_ns, available_ns, selected (expert
# IDs), and expert_bytes (bytes per selected expert). cycle_start.time_ns is
# the prediction decision time; cycle_end.time_ns closes the history window.
# Route labels are read only when their cycle is replayed, after its prediction
# decision. No existing Splash trace currently supplies this complete causal
# schema: its historical `routes` records have no request/cycle timestamps, so
# this tool rejects them instead of guessing cycle order or availability.
#
# This is a policy replay, not an SSD model or live performance measurement.
# The caller supplies RAM bytes, speculative bytes per cycle, and a nominal
# read service rate. It reports modeled readiness relative to route timestamps.

require 'json'
require 'optparse'

module IQ3HistoryReplay
  module_function

  def integer!(value, label, minimum: 0)
    unless value.is_a?(Integer) && value >= minimum
      raise "invalid #{label}: expected integer >= #{minimum}"
    end
    value
  end

  def parse(path)
    lines = File.readlines(path, chomp: true)
    raise "#{path}: empty trace" if lines.empty?
    records = lines.each_with_index.map do |line, index|
      begin
        JSON.parse(line)
      rescue JSON::ParserError => e
        raise "#{path}:#{index + 1}: malformed JSON: #{e.message}"
      end
    end
    raise "#{path}: missing begin/version 1" unless records.first == { 'type' => 'begin', 'version' => 1 }
    raise "#{path}: missing end record" unless records.last.is_a?(Hash) && records.last['type'] == 'end'
    records[1...-1]
  end

  def validate(records)
    requests = {}
    records.each do |r|
      raise 'record must be an object' unless r.is_a?(Hash)
      type = r['type']
      raise "unsupported record type #{type.inspect}; expected cycle_start, route, cycle_end" unless %w[cycle_start route cycle_end].include?(type)
      request = r['request']
      raise 'invalid request id' unless request.is_a?(String) && !request.empty?
      cycle = integer!(r['cycle'], 'cycle')
      state = (requests[request] ||= { next_cycle: 0, open: nil, last_time: -1, cycles: [], sizes: {} })
      time = integer!(r['time_ns'], 'time_ns')
      raise "nonmonotonic time for request #{request}" if time < state[:last_time]
      state[:last_time] = time

      case type
      when 'cycle_start'
        raise "cycle_start while another cycle is open for request #{request}" if state[:open]
        raise "nonsequential cycle for request #{request}: expected #{state[:next_cycle]}" unless cycle == state[:next_cycle]
        state[:open] = { cycle: cycle, start_ns: time, routes: [], seen_rows: {} }
      when 'route'
        open = state[:open]
        raise "route without open cycle for request #{request}" unless open && cycle == open[:cycle]
        layer = integer!(r['layer'], 'layer')
        row = integer!(r['row'], 'row')
        available = integer!(r['available_ns'], 'available_ns')
        raise 'route availability precedes route time' if available < time
        raise 'route time precedes cycle start' if time < open[:start_ns]
        raise 'duplicate layer/row route in a cycle' if open[:seen_rows][[layer, row]]
        selected = r['selected']
        raise 'invalid selected expert list' unless selected.is_a?(Array) && selected.all? { |e| e.is_a?(Integer) && e >= 0 }
        raise 'invalid expert_bytes' unless r['expert_bytes'].is_a?(Integer) && r['expert_bytes'].positive?
        selected.each do |expert|
          key = [layer, expert]
          old_size = state[:sizes][key]
          raise "conflicting expert size for layer #{layer}, expert #{expert}" if old_size && old_size != r['expert_bytes']
          state[:sizes][key] = r['expert_bytes']
        end
        open[:seen_rows][[layer, row]] = true
        open[:routes] << { layer: layer, time_ns: time, available_ns: available,
                           selected: selected.uniq, expert_bytes: r['expert_bytes'] }
      when 'cycle_end'
        open = state[:open]
        raise "cycle_end without matching cycle_start for request #{request}" unless open && cycle == open[:cycle]
        open[:end_ns] = time
        open[:routes].each do |route|
          raise 'route availability exceeds cycle end' if route[:available_ns] > time
        end
        state[:cycles] << open
        state[:open] = nil
        state[:next_cycle] += 1
      end
    end
    requests.each do |request, state|
      raise "incomplete cycle for request #{request}" if state[:open]
      raise "request #{request} has no complete cycles" if state[:cycles].empty?
    end
    requests
  end

  # History becomes visible only at cycle_end, and only after every route's
  # available_ns. Future labels never enter this method's history argument.
  def replay(path, ram_budget_bytes:, byte_budget_per_cycle:, read_bytes_per_second:, history_cycles: 1)
    [ram_budget_bytes, byte_budget_per_cycle, read_bytes_per_second, history_cycles].each do |v|
      raise 'budgets and read rate must be positive integers' unless v.is_a?(Integer) && v.positive?
    end
    requests = validate(parse(path))
    totals = Hash.new(0)
    request_reports = {}

    requests.each do |request, state|
      # Each request starts with empty history and empty cache. This deliberately
      # prevents cross-request route leakage and avoids assuming global cache state.
      history = []
      cache = {} # [layer, expert] => {bytes:, ready_ns:, last_used:}
      clock = 0
      io_free_ns = 0
      counters = Hash.new(0)
      state[:cycles].each do |cycle|
        now = cycle[:start_ns]
        raise "cycle starts before previous cycle completed for request #{request}" if history.any? && now < history.last[:end_ns]

        votes = Hash.new(0)
        history.last(history_cycles).each do |previous|
          previous[:routes].each do |route|
            route[:selected].each { |expert| votes[[route[:layer], expert]] += 1 }
          end
        end

        used_bytes = 0
        issued = {}
        candidates = votes.sort_by { |(layer, expert), count| [-count, layer, expert] }
        candidates.each do |(layer, expert), _count|
          key = [layer, expert]
          next if cache.key?(key) # includes in-flight: do not duplicate reads

          size = history.reverse_each.lazy.map do |previous|
            previous[:routes].find { |r| r[:layer] == layer && r[:selected].include?(expert) }&.dig(:expert_bytes)
          end.find(&:itself)
          next unless size # schema contains no size evidence for this candidate
          next if used_bytes + size > byte_budget_per_cycle
          next if size > ram_budget_bytes

          while cache.values.sum { |entry| entry[:bytes] } + size > ram_budget_bytes
            victim, = cache.min_by { |_id, entry| [entry[:last_used], entry[:ready_ns]] }
            break unless victim
            cache.delete(victim)
            counters[:evictions] += 1
          end
          # No hidden reservation: if the budget cannot fit, skip the candidate.
          next if cache.values.sum { |entry| entry[:bytes] } + size > ram_budget_bytes

          used_bytes += size
          duration = (size * 1_000_000_000 + read_bytes_per_second - 1) / read_bytes_per_second
          ready_ns = [now, io_free_ns].max + duration
          io_free_ns = ready_ns
          clock += 1
          cache[key] = { bytes: size, ready_ns: ready_ns, last_used: clock }
          issued[key] = size
          counters[:predicted] += 1
          counters[:speculative_bytes] += size
        end

        # Actual target routes are labels only from this point forward.
        actual = {}
        cycle[:routes].each do |route|
          route[:selected].each do |expert|
            key = [route[:layer], expert]
            actual[key] = true
            counters[:demands] += 1
            entry = cache[key]
            if entry && entry[:ready_ns] <= route[:time_ns]
              counters[:ready_hits] += 1
              entry[:last_used] = (clock += 1)
            else
              counters[:misses] += 1
              if entry
                counters[:late] += 1
              else
                counters[:cold_misses] += 1
              end
              size = route[:expert_bytes]
              if size <= ram_budget_bytes
                while cache.values.sum { |item| item[:bytes] } + size > ram_budget_bytes
                  victim, = cache.min_by { |_id, item| [item[:last_used], item[:ready_ns]] }
                  break unless victim
                  cache.delete(victim)
                  counters[:evictions] += 1
                end
                if cache.values.sum { |item| item[:bytes] } + size <= ram_budget_bytes
                  duration = (size * 1_000_000_000 + read_bytes_per_second - 1) / read_bytes_per_second
                  ready_ns = [route[:time_ns], io_free_ns].max + duration
                  io_free_ns = ready_ns
                  cache[key] = { bytes: size, ready_ns: ready_ns, last_used: (clock += 1) }
                  counters[:demand_bytes] += size
                end
              end
            end
          end
        end

        # Commit this cycle to history only after its explicit completion event.
        history << cycle
        unused = issued.reject { |key, _size| actual[key] }
        counters[:unused_predictions] += unused.size
        counters[:unused_prediction_bytes] += unused.values.sum
      end
      request_reports[request] = counters
      counters.each { |key, value| totals[key] += value }
    end

    { budgets: { ram_bytes: ram_budget_bytes, speculative_bytes_per_cycle: byte_budget_per_cycle,
                 modeled_read_bytes_per_second: read_bytes_per_second, history_cycles: history_cycles },
      requests: request_reports, totals: totals }
  end

  def run(argv)
    options = {}
    parser = OptionParser.new do |o|
      o.banner = 'Usage: iq3_history_replay.rb --trace TRACE --ram-bytes N --cycle-bytes N --read-bytes-per-second N [--history-cycles N]'
      o.on('--trace PATH', 'Causal JSONL route trace') { |v| options[:trace] = v }
      o.on('--ram-bytes N', Integer, 'Resident expert RAM budget in bytes') { |v| options[:ram] = v }
      o.on('--cycle-bytes N', Integer, 'Maximum speculative bytes issued per cycle') { |v| options[:cycle] = v }
      o.on('--read-bytes-per-second N', Integer, 'Assumed read service rate for modeled readiness') { |v| options[:rate] = v }
      o.on('--history-cycles N', Integer, 'Completed prior cycles included in route history (default 1)') { |v| options[:history] = v }
    end
    parser.parse!(argv)
    raise parser.to_s unless options[:trace] && argv.empty? && options[:ram] && options[:cycle] && options[:rate]
    puts JSON.pretty_generate(replay(options[:trace], ram_budget_bytes: options[:ram],
      byte_budget_per_cycle: options[:cycle], read_bytes_per_second: options[:rate],
      history_cycles: options.fetch(:history, 1)))
  end
end

if $PROGRAM_NAME == __FILE__
  begin
    IQ3HistoryReplay.run(ARGV)
  rescue StandardError => e
    warn e.message
    exit 1
  end
end
