#!/usr/bin/env ruby
# frozen_string_literal: true

# Offline causal replay for request-local previous-cycle route history.
#
# Input is JSONL with one {"type":"begin","version":1} record, then
# cycle_start, route, and cycle_end records, and an end record with `events`
# equal to the number of interior records, `dropped: 0`, and `truncated: false`.
# A route has request, cycle, layer, row, time_ns, available_ns, retained,
# selected (expert IDs), and expert_bytes (bytes per selected expert).
# `retained: true` means the row belongs to committed continuation; only those
# rows enter future route history. Unretained rows still score current-cycle
# predictions because the target actually executed them. cycle_start.time_ns is
# the prediction decision time; cycle_end.time_ns closes the history window.
# Route labels are read only when their cycle is replayed, after its prediction
# decision. Current Splash MoE route records do include `timestamp_ns` and
# `row_contexts` ([request, cycle, lane, logicalPosition]), plus flattened
# selected routes. They are not accepted directly: they do not encode the
# replay's explicit next-cycle decision time, retained-row status, or trusted
# per-expert byte sizes, and timestamps of route serialization alone do not
# prove when history was available to a prefetch decision. An adapter must
# supply those fields from trace evidence rather than infer them.
#
# This is a policy replay, not an SSD model or live performance measurement.
# The caller supplies RAM bytes, speculative bytes per cycle, and a nominal
# serial read service rate. Late demands wait on an existing read; no second
# read is invented. Unfinished reads cannot be evicted. If no ready slot can be
# reclaimed, speculation is skipped; an unslotted demand read is still modeled.
# Summed route waits can overlap, so they are not exposed wall time or throughput.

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
    ending = records.last
    raise "#{path}: missing end record" unless ending.is_a?(Hash) && ending['type'] == 'end'
    raise "#{path}: end record must declare events, dropped, and truncated" unless ending.key?('events') && ending.key?('dropped') && ending.key?('truncated')
    expected_events = records.length - 2
    raise "#{path}: invalid end event count" unless ending['events'].is_a?(Integer) && ending['events'] == expected_events
    raise "#{path}: dropped records in complete trace" unless ending['dropped'] == 0
    raise "#{path}: truncated trace cannot be replayed" unless ending['truncated'] == false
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
        raise 'invalid retained flag' unless [true, false].include?(r['retained'])
        raise 'invalid expert_bytes' unless r['expert_bytes'].is_a?(Integer) && r['expert_bytes'].positive?
        selected.each do |expert|
          key = [layer, expert]
          old_size = state[:sizes][key]
          raise "conflicting expert size for layer #{layer}, expert #{expert}" if old_size && old_size != r['expert_bytes']
          state[:sizes][key] = r['expert_bytes']
        end
        open[:seen_rows][[layer, row]] = true
        open[:routes] << { layer: layer, row: row, time_ns: time, available_ns: available,
                           retained: r['retained'],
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

  # Reclaim only entries that are ready at `now`. In-flight reads retain their
  # slots until ready, even if that means the new candidate cannot be admitted.
  def make_room(cache, needed, budget, now, counters)
    ready = cache.select { |_key, entry| entry[:ready_ns] <= now }
                  .sort_by { |_key, entry| entry[:last_used] }
    occupied = cache.values.sum { |entry| entry[:bytes] }
    reclaimable = ready.sum { |_key, entry| entry[:bytes] }
    return false if occupied - reclaimable + needed > budget

    ready.each do |key, entry|
      break if occupied + needed <= budget

      cache.delete(key)
      occupied -= entry[:bytes]
      counters[:evictions] += 1
    end
    true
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
      pending_reads = {} # Includes read-through demand I/O with no cache slot.
      clock = 0
      io_free_ns = 0
      counters = Hash.new(0)
      state[:cycles].each do |cycle|
        now = cycle[:start_ns]
        raise "cycle starts before previous cycle completed for request #{request}" if history.any? && now < history.last[:end_ns]

        votes = Hash.new(0)
        history.last(history_cycles).each do |previous|
          previous[:routes].select { |route| route[:retained] }.each do |route|
            route[:selected].each { |expert| votes[[route[:layer], expert]] += 1 }
          end
        end

        used_bytes = 0
        issued = {}
        candidates = votes.sort_by { |(layer, expert), count| [-count, layer, expert] }
        candidates.each do |(layer, expert), _count|
          key = [layer, expert]
          if (entry = cache[key])
            counters[entry[:ready_ns] <= now ? :candidate_already_resident : :candidate_inflight_shared] += 1
            next
          end
          if pending_reads[key] && pending_reads[key] > now
            counters[:candidate_inflight_shared] += 1
            next
          end

          size = history.reverse_each.lazy.map do |previous|
            previous[:routes].find { |r| r[:layer] == layer && r[:selected].include?(expert) }&.dig(:expert_bytes)
          end.find(&:itself)
          next unless size # schema contains no size evidence for this candidate
          if used_bytes + size > byte_budget_per_cycle
            counters[:cycle_byte_budget_skips] += 1
            next
          end
          if size > ram_budget_bytes
            counters[:ram_budget_skips] += 1
            next
          end
          unless make_room(cache, size, ram_budget_bytes, now, counters)
            counters[:capacity_deferred] += 1
            counters[:capacity_deferred_bytes] += size
            next
          end

          used_bytes += size
          duration = (size * 1_000_000_000 + read_bytes_per_second - 1) / read_bytes_per_second
          ready_ns = [now, io_free_ns].max + duration
          io_free_ns = ready_ns
          clock += 1
          cache[key] = { bytes: size, ready_ns: ready_ns, last_used: clock }
          pending_reads[key] = ready_ns
          issued[key] = size
          counters[:predicted] += 1
          counters[:speculative_bytes] += size
        end

        # Actual target routes are labels only from this point forward. Every
        # executed row scores, including unretained rows; only retained rows
        # become continuation history below.
        actual = {}
        cycle[:routes].each do |route|
          route[:selected].each do |expert|
            key = [route[:layer], expert]
            actual[key] = true
            counters[:demands] += 1
            entry = cache[key]
            pending_ready_ns = pending_reads[key]
            if entry && entry[:ready_ns] <= route[:time_ns]
              counters[:ready_hits] += 1
              entry[:last_used] = (clock += 1)
            else
              counters[:misses] += 1
              size = route[:expert_bytes]
              duration = (size * 1_000_000_000 + read_bytes_per_second - 1) / read_bytes_per_second
              if entry || (pending_ready_ns && pending_ready_ns > route[:time_ns])
                # Promote the existing speculative/in-flight read to demand.
                # It remains the sole read and keeps its original slot/metadata.
                counters[:late] += 1
                ready_ns = entry ? entry[:ready_ns] : pending_ready_ns
                wait_ns = [ready_ns - route[:time_ns], 0].max
                counters[:summed_modeled_route_wait_ns] += wait_ns
                counters[:max_modeled_route_wait_ns] = [counters[:max_modeled_route_wait_ns], wait_ns].max
                entry[:last_used] = (clock += 1) if entry
              else
                counters[:cold_misses] += 1
                ready_ns = [route[:time_ns], io_free_ns].max + duration
                io_free_ns = ready_ns
                pending_reads[key] = ready_ns
                wait_ns = ready_ns - route[:time_ns]
                counters[:summed_modeled_route_wait_ns] += wait_ns
                counters[:max_modeled_route_wait_ns] = [counters[:max_modeled_route_wait_ns], wait_ns].max
                counters[:demand_bytes] += size
                if size <= ram_budget_bytes && make_room(cache, size, ram_budget_bytes, route[:time_ns], counters)
                  cache[key] = { bytes: size, ready_ns: ready_ns, last_used: (clock += 1) }
                else
                  # Demand still proceeds through the modeled reader, but no
                  # cache slot is assigned while every slot is in flight.
                  counters[:demand_uncached] += 1
                end
              end
            end
          end
        end

        # Commit this cycle to history only after its explicit completion event.
        counters[:history_rows] += cycle[:routes].count { |route| route[:retained] }
        counters[:unretained_rows_excluded_from_history] += cycle[:routes].count { |route| !route[:retained] }
        history << cycle
        not_selected = issued.reject { |key, _size| actual[key] }
        # Identity-only cycle accounting: this does not establish that the
        # prefetched bytes survived to use, nor that a later cycle did not use them.
        counters[:not_selected_same_cycle] += not_selected.size
        counters[:not_selected_same_cycle_candidate_bytes] += not_selected.values.sum
      end
      request_reports[request] = counters
      counters.each { |key, value| totals[key] += value }
    end

    { accounting: {
        not_selected_same_cycle: 'Candidate identity absent from this cycle routes only; does not imply byte eviction, nonconsumption, or lack of later-cycle reuse.',
        summed_modeled_route_wait_ns: 'Sum of per-route modeled waits; waits can overlap and this is not exposed wall time or throughput.'
      },
      budgets: { ram_bytes: ram_budget_bytes, speculative_bytes_per_cycle: byte_budget_per_cycle,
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
