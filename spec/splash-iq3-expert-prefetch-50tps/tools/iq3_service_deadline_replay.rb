#!/usr/bin/env ruby
# frozen_string_literal: true

# Offline finite-service replay. This is a hypothetical scheduling bound, not
# a causal predictor or a physical-device throughput measurement.
require 'json'
require 'optparse'
require 'zlib'

module IQ3ServiceDeadlineReplay
  module_function

  def job_before?(a, b)
    (a[:deadline] <=> b[:deadline]).negative? ||
      (a[:deadline] == b[:deadline] && a[:id] < b[:id])
  end

  def heap_push(heap, item)
    index = heap.length
    heap << item
    while index.positive?
      parent = (index - 1) / 2
      break unless job_before?(heap[index], heap[parent])
      heap[index], heap[parent] = heap[parent], heap[index]
      index = parent
    end
  end

  def heap_pop(heap)
    return if heap.empty?
    first = heap[0]
    tail = heap.pop
    unless heap.empty?
      heap[0] = tail
      index = 0
      loop do
        left = index * 2 + 1
        right = left + 1
        child = if right < heap.length && job_before?(heap[right], heap[left])
                  right
                else
                  left
                end
        break if child >= heap.length || !job_before?(heap[child], heap[index])
        heap[index], heap[child] = heap[child], heap[index]
        index = child
      end
    end
    first
  end

  def read_events(path)
    kept = %w[pool_init route_begin route_end route_miss_source slot_published read_start read_finish]
    io = path.end_with?('.gz') ? Zlib::GzipReader.open(path) : File.open(path, 'r')
    events = []
    io.each_line do |line|
      event = JSON.parse(line)
      events << event if kept.include?(event['kind'])
    end
    io.close
    events
  end

  def build_jobs(events, request:, target_tokens:, target_tps:, release:)
    decode_routes = events.select do |e|
      e['kind'] == 'route_begin' && e['phase'] == 'decode' && e['request'].to_s == request.to_s
    end
    raise 'no decode routes for request' if decode_routes.empty?
    pool_slots = events.select { |e| e['kind'] == 'pool_init' }.to_h do |e|
      [e['pool'], e['slots']]
    end
    raise 'trace has no pool capacity inventory' if pool_slots.empty?
    raise 'invalid pool capacity inventory' unless pool_slots.values.all? { |slots| slots.is_a?(Integer) && slots.positive? }
    route_ids = decode_routes.to_h { |e| [e['route'], true] }
    decode_ends = events.select do |e|
      e['kind'] == 'route_end' && e['request'].to_s == request.to_s && route_ids[e['route']]
    end
    raise 'route begin/end mismatch' unless decode_ends.length == decode_routes.length
    origin = decode_routes.map { |e| e['timestamp_ns'] }.min
    trace_end = decode_ends.map { |e| e['timestamp_ns'] }.max
    trace_span = trace_end - origin
    raise 'zero decode route duration' unless trace_span.positive?
    horizon_ns = (target_tokens.to_f / target_tps * 1e9).round
    misses = events.select do |e|
      e['kind'] == 'route_miss_source' && e['request'].to_s == request.to_s && route_ids[e['route']] && !e['source_ready']
    end
    raise 'no source-not-ready misses' if misses.empty?

    # The horizon is compressed to the requested target decode duration. The
    # source trace's route/decode-cycle ordering is retained; service rates are
    # not scaled. This asks whether 50 tps is possible under the stated model.
    cycle_starts = decode_routes.group_by { |e| e['cycle'] }.transform_values { |rows| rows.map { |e| e['timestamp_ns'] }.min }
    cycle_ends = events.select do |e|
      e['kind'] == 'route_end' && e['request'].to_s == request.to_s && route_ids[e['route']]
    end.group_by { |e| e['cycle'] }.transform_values { |rows| rows.map { |e| e['timestamp_ns'] }.max }
    cycle_keys = cycle_starts.keys.sort
    cycle_rank = cycle_keys.each_with_index.to_h
    demand_by_expert = Hash.new { |h, k| h[k] = [] }
    demand_rows = []
    misses.each do |m|
      key = [m['block'], m['pool'], m['expert']]
      # Each source-not-ready event is the exact route lookup deadline.
      deadline = ((m['timestamp_ns'] - origin).to_f / trace_span * horizon_ns).round
      release_ns = case release
                   when :decode_start then 0
                   when :previous_cycle then
                     prior = cycle_keys.select { |c| cycle_rank[c] < cycle_rank.fetch(m['cycle']) }.last
                     prior ? cycle_ends.fetch(prior) : origin
                   else raise 'invalid release assumption'
                   end
      release_scaled = release_ns <= origin ? 0 : ((release_ns - origin).to_f / trace_span * horizon_ns).round
      row = { deadline: deadline, release: release_scaled, cycle: m['cycle'], route: m['route'],
              sequence: m['sequence'], timestamp_ns: m['timestamp_ns'] }
      demand_by_expert[key] << row
      demand_rows << [key, row]
    end

    publications = Hash.new { |h, k| h[k] = [] }
    events.each do |e|
      next unless e['kind'] == 'slot_published'
      publications[[e['block'], e['pool'], e['expert']]] << e['sequence']
    end

    signature = %w[block pool expert_first expert_count projection piece_from bytes speculative]
    starts = {}
    extents = []
    events.each do |e|
      next unless %w[read_start read_finish].include?(e['kind'])
      sig = signature.map { |k| e[k] }
      if e['kind'] == 'read_start'
        (starts[sig] ||= []) << e
      else
        start = starts.fetch(sig, []).shift
        raise 'unpaired read_finish' unless start
        next if start['bytes'].to_i <= 0
        extents << { bytes: start['bytes'], start_sequence: start['sequence'], start_ns: start['timestamp_ns'],
                  finish_sequence: e['sequence'], finish_ns: e['timestamp_ns'], signature: sig,
                  experts: (start['expert_first']...(start['expert_first'] + start['expert_count'])).map do |expert|
                    [start['block'], start['pool'], expert]
                  end, pool: start['pool'], block: start['block'], expert_count: start['expert_count'],
                  source_speculative: start['speculative'] }
      end
    end
    raise 'unpaired read_start' unless starts.values.all?(&:empty?)
    selected = {}
    extents_by_expert = Hash.new { |h, k| h[k] = [] }
    extents.each do |extent|
      extent[:experts].each { |key| extents_by_expert[key] << extent }
    end
    demand_rows.each do |key, demand|
      publication = publications[key].find { |sequence| sequence > demand[:sequence] }
      next unless publication
      extents_by_expert[key].each do |extent|
        next unless extent[:finish_sequence] <= publication && extent[:finish_ns] >= demand[:timestamp_ns]
        selected[extent[:start_sequence]] ||= { extent: extent, demands: [] }
        selected[extent[:start_sequence]][:demands] << demand
      end
    end
    jobs = selected.values.each_with_index.map do |entry, index|
      extent = entry[:extent]
      demand = entry[:demands].min_by { |d| d[:deadline] }
      { id: index, bytes: extent[:bytes], release: demand[:release], deadline: demand[:deadline],
        route: demand[:route], key: extent[:signature], pool: extent[:pool],
        block: extent[:block], experts: extent[:expert_count], source_speculative: extent[:source_speculative] }
    end
    raise 'no demand-matched read extents' if jobs.empty?
    { jobs: jobs, origin: origin, horizon_ns: horizon_ns, demand_count: misses.length,
      source_bytes: jobs.sum { |j| j[:bytes] }, cycles: cycle_keys.length,
      pool_slots: pool_slots }
  end

  # Non-preemptive EDF, work-conserving, shared aggregate bandwidth. Completed
  # bytes stay staged until their deadline. Returns exact simulated metrics.
  def schedule(jobs, readers:, bytes_per_second:, staging_bytes:)
    raise 'readers must be positive' unless readers.is_a?(Integer) && readers.positive?
    raise 'service rate must be positive' unless bytes_per_second.is_a?(Numeric) && bytes_per_second.positive?
    raise 'staging budget must be positive' unless staging_bytes.is_a?(Integer) && staging_bytes.positive?
    pending = jobs.sort_by { |j| [j[:release], j[:deadline], j[:id]] }
    pending_index = 0
    ready = []
    active = []
    completed = []
    time = pending.map { |j| j[:release] }.min
    staged = 0
    inflight_bytes = 0
    peak_staged = 0
    late = []
    route_tardiness = Hash.new(0)
    route_late_bytes = Hash.new(0)
    until pending_index >= pending.length && ready.empty? && active.empty? && completed.empty?
      # Free staged data at its demand deadline; late completion waits at demand.
      completed.sort_by! { |c| c[:deadline] }
      while completed.first && completed.first[:deadline] <= time
        item = completed.shift
        staged -= item[:bytes]
        late << item if item[:finish] > item[:deadline]
        tardiness = [item[:finish] - item[:deadline], 0].max
        route_tardiness[item[:route]] += tardiness
        route_late_bytes[item[:route]] += item[:bytes] if tardiness.positive?
      end
      break if pending_index >= pending.length && ready.empty? && active.empty? && completed.empty?
      while pending_index < pending.length && pending[pending_index][:release] <= time
        heap_push(ready, pending[pending_index])
        pending_index += 1
      end
      while active.length < readers && !ready.empty?
        job = ready[0]
        break if staged + inflight_bytes + job[:bytes] > staging_bytes
        heap_pop(ready)
        active << { job: job, remaining: job[:bytes].to_f }
        inflight_bytes += job[:bytes]
        peak_staged = [peak_staged, staged + inflight_bytes].max
      end
      next_finish = active.empty? ? nil : time + (active.map { |a| a[:remaining] }.min * active.length / bytes_per_second * 1e9).ceil
      next_release = pending_index < pending.length ? pending[pending_index][:release] : nil
      next_deadline = completed.map { |c| c[:deadline] }.select { |v| v > time }.min
      next_time = [next_finish, next_release, next_deadline].compact.min
      raise 'scheduler deadlock: staging budget cannot fit one extent' unless next_time
      elapsed = next_time - time
      active.each { |a| a[:remaining] -= elapsed * bytes_per_second / 1e9 / active.length } unless active.empty?
      time = next_time
      active.select { |a| a[:remaining] <= 0.5 }.each do |a|
        job = a[:job]
        inflight_bytes -= job[:bytes]
        staged += job[:bytes]
        peak_staged = [peak_staged, staged].max
        raise 'staging capacity exceeded' if staged > staging_bytes
        completed << { bytes: job[:bytes], deadline: job[:deadline], finish: time, route: job[:route] }
      end
      active.reject! { |a| a[:remaining] <= 0.5 }
    end
    { late_extents: late.length, late_bytes: late.sum { |j| j[:bytes] },
      total_bytes: jobs.sum { |j| j[:bytes] }, peak_staged_bytes: peak_staged,
      sum_extent_tardiness_ns: route_tardiness.values.sum,
      max_route_sum_extent_tardiness_ns: route_tardiness.values.max || 0,
      max_route_late_bytes: route_late_bytes.values.max || 0,
      makespan_ns: time - jobs.map { |j| j[:release] }.min }
  end
end

if $PROGRAM_NAME == __FILE__
  options = { request: 1, tokens: 128, target_tps: 50.0, release: 'previous_cycle',
              readers: 32, rates: '2650000000,5000000000,10000000000',
              staging_mib: '128,512,1024' }
  OptionParser.new do |parser|
    parser.banner = 'Usage: iq3_service_deadline_replay.rb --trace TRACE [options]'
    parser.on('--trace PATH') { |v| options[:trace] = v }
    parser.on('--request ID', Integer) { |v| options[:request] = v }
    parser.on('--tokens N', Integer) { |v| options[:tokens] = v }
    parser.on('--target-tps N', Float) { |v| options[:target_tps] = v }
    parser.on('--release MODE', %w[decode_start previous_cycle]) { |v| options[:release] = v }
    parser.on('--readers N', Integer) { |v| options[:readers] = v }
    parser.on('--rates LIST', 'Comma-separated aggregate bytes/s') { |v| options[:rates] = v }
    parser.on('--staging-mib LIST', 'Comma-separated staging budgets in MiB') { |v| options[:staging_mib] = v }
    parser.on('-h', '--help') { puts parser; exit 0 }
  end.parse!
  raise OptionParser::MissingArgument, '--trace' unless options[:trace]
  raise 'tokens and target tps must be positive' unless options[:tokens].positive? && options[:target_tps].positive?

  events = IQ3ServiceDeadlineReplay.read_events(options[:trace])
  built = IQ3ServiceDeadlineReplay.build_jobs(events, request: options[:request],
                                               target_tokens: options[:tokens], target_tps: options[:target_tps],
                                               release: options[:release].to_sym)
  rates = options[:rates].split(',').map { |value| Integer(value, 10) }
  staging = options[:staging_mib].split(',').map { |value| Integer(value, 10) * 1024 * 1024 }
  results = rates.product(staging).map do |rate, bytes|
    IQ3ServiceDeadlineReplay.schedule(built[:jobs], readers: options[:readers],
                                      bytes_per_second: rate, staging_bytes: bytes).merge(
      release: options[:release], readers: options[:readers], rate_bytes_per_second: rate,
      staging_bytes: bytes)
  end
  puts JSON.pretty_generate({ input: { trace: options[:trace], request: options[:request],
                                       target_tokens: options[:tokens], target_tps: options[:target_tps],
                                       jobs: built[:jobs].length, demand_events: built[:demand_count],
                                       source_bytes: built[:source_bytes], cycles: built[:cycles],
                                       pool_slots: built[:pool_slots],
                               model: 'observed 86-slot miss set; finite shared service; EDF; staging held until exact source-demand deadline; not physical I/O or causal prediction' },
                               results: results })
end
