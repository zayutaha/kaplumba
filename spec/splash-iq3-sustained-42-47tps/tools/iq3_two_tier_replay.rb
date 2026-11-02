#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'optparse'
require 'zlib'
require_relative 'iq3_trace_validate'

# Deterministic offline policy replay. Each request receives a fresh cache:
# per-block L1 LRU pools and one global exclusive-victim L2 LRU pool. L2 hits
# move slot identity only; this model does not charge payload-copy traffic.
module IQ3TwoTierReplay
  class ReplayError < StandardError; end

  VERIFY_ROWS = 8

  Access = Struct.new(:block, :expert, :request, :phase, :cycle, :timestamp, keyword_init: true)
  Route = Struct.new(:request, :route, :block, :cycle, :phase, :rows, :demand_count,
                     :demand_seen, :ended, :timestamp, keyword_init: true)
  Prediction = Struct.new(:source_route, :producer_block, :demand_block, :timestamp,
                          :request, :cycle, :contexts, :verify_rows, :candidates,
                          :labels, :active_rows, keyword_init: true)

  class LRU
    attr_reader :capacity

    def initialize(capacity)
      @capacity = capacity
      @entries = {}
    end

    def hit?(key)
      return false unless @entries.key?(key)

      @entries.delete(key)
      @entries[key] = true
      true
    end

    def include?(key)
      @entries.key?(key)
    end

    def delete(key)
      @entries.delete(key)
    end

    # Returns [evicted_key, incoming_dropped]. Protected resident entries are
    # never evicted. If all entries are protected, the incoming victim is
    # discarded, preserving the bounded capacity and protected residents.
    def insert(key, protected_keys: {})
      return [nil, false] if capacity.zero?

      @entries.delete(key)
      @entries[key] = true
      return [nil, false] if @entries.length <= capacity

      victim = @entries.keys.find { |candidate| !protected_keys.key?(candidate) }
      if victim.nil?
        @entries.delete(key)
        return [nil, true]
      end
      if victim == key
        @entries.delete(key)
        return [nil, true]
      end

      @entries.delete(victim)
      [victim, false]
    end
  end

  module_function

  def replay(path:, l1_slots:, l2_slots:, slot_bytes:, request: 'all', phase: 'decode',
             coverage: nil, precision: nil, seed: 42, moe_routes: nil)
    validate_options!(l1_slots, l2_slots, slot_bytes, request, phase, coverage, precision, seed)
    trace_info = IQ3TraceValidate.validate(path)
    accesses, cycle_sets, block_universe, slot_routes, predictions = parse_route_trace(path)

    if moe_routes && (!coverage.nil? || !precision.nil?)
      raise ReplayError, 'actual shadow predictions and synthetic coverage/precision are mutually exclusive'
    end
    if predictions.any? && !moe_routes
      raise ReplayError, 'shadow_prediction events are present; --moe-routes is required for exact causal joining'
    end
    if moe_routes && predictions.empty?
      raise ReplayError, 'MoE route input was supplied but the slot trace has no shadow_prediction events'
    end
    if moe_routes
      predictions = join_shadow_predictions(predictions, slot_routes, accesses, moe_routes)
    end

    request_ids = accesses.map(&:request).uniq
    selected_requests = request == 'all' ? request_ids : request_ids.select { |id| id == request.to_s }
    raise ReplayError, "request #{request.inspect} not found in route trace" if selected_requests.empty?

    synthetic = !coverage.nil?
    per_request = selected_requests.map do |request_id|
      request_accesses = accesses.select { |access| access.request == request_id }
      sets = cycle_sets.select { |key, _| key[0] == request_id }
      universe = block_universe.select { |key, _| key[0] == request_id }
      request_predictions = predictions.select { |prediction| prediction.request == request_id }
      protected_by_cycle = if synthetic
                             synthetic_predictions(sets, universe, coverage, precision, seed)
                           elsif moe_routes
                             actual_predictions(request_predictions)
                           else
                             {}
                           end
      run_request(request_id, request_accesses, protected_by_cycle,
                  l1_slots, l2_slots, slot_bytes, phase)
    end

    aggregate = aggregate_results(per_request)
    prediction_result = if synthetic
                          {
                            mode: 'synthetic_coverage_precision',
                            requested_coverage: coverage, requested_precision: precision, seed: seed,
                            note: 'offline synthetic candidates sampled from next-cycle routes; not a live predictor'
                          }
                        elsif moe_routes
                          actual_prediction_stats(predictions.select do |prediction|
                            selected_requests.include?(prediction.request)
                          end)
                        end
    {
      input: File.expand_path(path),
      input_records: trace_info.records,
      moe_routes_input: moe_routes && File.expand_path(moe_routes),
      cache_policy: 'per-block LRU L1 + global exclusive-victim LRU L2',
      request_selection: request,
      phase_scored: phase,
      state_warmup: 'all phases of each selected request; cache reset between requests',
      l1_slots_per_block: l1_slots,
      l2_slots: l2_slots,
      slot_bytes: slot_bytes,
      prediction_mode: synthetic ? 'synthetic_coverage_precision' : (moe_routes ? 'actual_shadow_prediction' : 'none'),
      prediction: prediction_result,
      results: per_request,
      totals: aggregate,
      limitations: [
        'logical slot bytes only; no per-layout arena sizing',
        'L2 hit is modeled as a zero-copy slot claim; no SSD, staging, repack, deadline, lease, or GPU timing cost',
        'synthetic protection uses future trace routes and is not evidence for live predictor quality',
        'actual shadow predictions require an exact MoE route identity join; row batches spanning request/cycle are rejected'
      ]
    }
  end

  def parse_route_trace(path)
    accesses = []
    routes = {}
    predictions = []
    cycle_sets = Hash.new { |hash, key| hash[key] = [] }
    block_universe = Hash.new { |hash, key| hash[key] = {} }

    open_trace(path) do |input|
      input.each_line.with_index(1) do |line, line_number|
        row = JSON.parse(line)
        next if %w[begin end].include?(row['type'])
        fail_input(path, line_number, "unexpected slot trace record type #{row['type'].inspect}") unless row['type'] == 'event'

        kind = row['kind']
        if kind == 'shadow_prediction'
          predictions << parse_shadow_prediction(row, path, line_number)
          next
        end
        next unless %w[route_begin route_hit route_miss route_miss_source route_end].include?(kind)

        route = required_scalar(row, 'route', path, line_number)
        request = required_scalar(row, 'request', path, line_number).to_s
        route_key = [request, route.to_s]

        case kind
        when 'route_begin'
          if routes.key?(route_key)
            fail_input(path, line_number, "duplicate route_begin for request=#{request} route=#{route}")
          end
          block = required_nonnegative_integer(row, 'block', path, line_number)
          cycle = required_nonnegative_integer(row, 'cycle', path, line_number)
          phase = row['phase']
          unless phase.is_a?(String) && !phase.empty?
            fail_input(path, line_number, 'route_begin phase must be a non-empty string')
          end
          routes[route_key] = Route.new(request: request, route: route.to_s,
                                        block: block, cycle: cycle, phase: phase,
                                        rows: row['rows'],
                                        demand_count: nil, demand_seen: 0, ended: false,
                                        timestamp: optional_timestamp(row, path, line_number))
        when 'route_end'
          context = route_context(routes, route_key, path, line_number)
          check_context_fields(row, context, path, line_number)
          if context.ended
            fail_input(path, line_number, "duplicate route_end for request=#{request} route=#{route}")
          end
          count = required_nonnegative_integer(row, 'demand_count', path, line_number)
          if count != context.demand_seen
            fail_input(path, line_number,
                       "route_end demand_count=#{count}, observed #{context.demand_seen} route demands")
          end
          context.demand_count = count
          context.ended = true
        when 'route_hit', 'route_miss', 'route_miss_source'
          context = route_context(routes, route_key, path, line_number)
          check_context_fields(row, context, path, line_number)
          if context.ended
            fail_input(path, line_number, "#{kind} appears after route_end")
          end
          next if kind == 'route_miss_source'

          expert = required_nonnegative_integer(row, 'expert', path, line_number)
          context.demand_seen += 1
          access = Access.new(block: context.block, expert: expert, request: request,
                              phase: context.phase, cycle: context.cycle,
                              timestamp: optional_timestamp(row, path, line_number))
          accesses << access
          cycle_sets[[request, context.block, context.cycle]] << expert
          block_universe[[request, context.block]][expert] = true
        end
      rescue JSON::ParserError => e
        fail_input(path, line_number, "invalid JSON: #{e.message}")
      end
    end

    routes.each_value do |context|
      next if context.ended

      raise ReplayError, "#{path}: route_begin missing route_end for request=#{context.request} route=#{context.route}"
    end
    validate_prediction_sources!(predictions, routes, path)
    raise ReplayError, "#{path}: no route_hit/route_miss demand records found" if accesses.empty?
    [accesses, cycle_sets, block_universe, routes.values, predictions]
  rescue Zlib::Error, IOError, SystemCallError => e
    raise ReplayError, "#{path}: #{e.class}: #{e.message}"
  end

  def parse_shadow_prediction(row, path, line)
    source_route = required_nonnegative_integer(row, 'source_route', path, line)
    producer = required_nonnegative_integer(row, 'producer_block', path, line)
    demand = required_nonnegative_integer(row, 'demand_block', path, line)
    fail_input(path, line, 'demand_block must equal producer_block + 1') unless demand == producer + 1
    count = required_nonnegative_integer(row, 'rows', path, line)
    fail_input(path, line, 'rows must be positive') unless count.positive?
    timestamp = required_timestamp(row, path, line)

    raw_contexts = row['row_contexts']
    unless raw_contexts.is_a?(Array) && raw_contexts.length == count
      fail_input(path, line, 'row_contexts length must equal rows')
    end
    contexts = raw_contexts.map.with_index do |context, index|
      unless context.is_a?(Array) && context.length == 4 && context.all? { |value| value.is_a?(Integer) && value >= 0 }
        fail_input(path, line, "row_contexts[#{index}] must be four non-negative integers")
      end
      context
    end
    fail_input(path, line, 'row_contexts contains duplicate row identities') unless contexts.uniq.length == count
    scopes = contexts.map { |request, cycle, _lane, _position| [request, cycle] }.uniq
    unless scopes.length == 1
      fail_input(path, line, 'row_contexts spans multiple request/cycle scopes; slot demand alignment is ambiguous')
    end
    request, cycle = scopes.first

    verify_rows = row['verify_rows']
    unless verify_rows.is_a?(Array)
      fail_input(path, line, 'verify_rows must be an array')
    end
    unless verify_rows.empty? || (count % VERIFY_ROWS).zero? && verify_rows.length == count / VERIFY_ROWS
      fail_input(path, line, "verify_rows must be empty or contain rows/ #{VERIFY_ROWS} lane counts")
    end
    verify_rows.each_with_index do |value, index|
      unless value.is_a?(Integer) && value.between?(1, VERIFY_ROWS)
        fail_input(path, line, "verify_rows[#{index}] must be between 1 and #{VERIFY_ROWS}")
      end
    end

    raw_candidates = row['candidates']
    unless raw_candidates.is_a?(Array) && raw_candidates.length == count
      fail_input(path, line, 'candidates length must equal rows')
    end
    candidates = raw_candidates.map.with_index do |candidate_row, index|
      unless candidate_row.is_a?(Array) && candidate_row.all? { |expert| expert.is_a?(Integer) && expert >= 0 }
        fail_input(path, line, "candidates[#{index}] must be an array of non-negative expert ids")
      end
      fail_input(path, line, "candidates[#{index}] contains duplicate expert ids") unless candidate_row.uniq.length == candidate_row.length
      candidate_row
    end

    Prediction.new(source_route: source_route, producer_block: producer, demand_block: demand,
                   timestamp: timestamp, request: request.to_s, cycle: cycle, contexts: contexts,
                   verify_rows: verify_rows, candidates: candidates)
  end

  def validate_prediction_sources!(predictions, routes, path)
    seen = {}
    seen_scopes = {}
    predictions.each do |prediction|
      identity = [prediction.demand_block, prediction.contexts]
      if seen.key?(identity)
        raise ReplayError, "#{path}: duplicate shadow_prediction target identity (demand_block=#{prediction.demand_block})"
      end
      seen[identity] = true
      scope = [prediction.request, prediction.cycle, prediction.demand_block]
      if seen_scopes.key?(scope)
        raise ReplayError,
              "#{path}: multiple shadow_prediction records for request=#{prediction.request} cycle=#{prediction.cycle} block=#{prediction.demand_block}; demand join is ambiguous"
      end
      seen_scopes[scope] = true

      source = routes[[prediction.request, prediction.source_route.to_s]]
      unless source
        raise ReplayError,
              "#{path}: shadow_prediction source_route=#{prediction.source_route} has no route_begin for request=#{prediction.request}"
      end
      unless source.block == prediction.producer_block && source.cycle == prediction.cycle
        raise ReplayError,
              "#{path}: shadow_prediction source_route=#{prediction.source_route} block/cycle differs from its row_contexts"
      end
      if source.rows && source.rows != prediction.contexts.length
        raise ReplayError,
              "#{path}: shadow_prediction row count differs from source_route=#{prediction.source_route}"
      end
      unless source.phase == 'decode'
        raise ReplayError, "#{path}: shadow_prediction source_route=#{prediction.source_route} is not a decode route"
      end
      unless source.timestamp && source.timestamp < prediction.timestamp
        raise ReplayError, "#{path}: shadow_prediction is not later than its source_route"
      end
    end
  end

  # Joins cache predictor events to the actual MoE target route by full row
  # identity, rather than relying on record order or block/cycle arithmetic.
  def join_shadow_predictions(predictions, slot_routes, accesses, moe_path)
    IQ3TraceValidate.validate(moe_path)
    target_routes = parse_moe_routes(moe_path)
    target_index = {}
    target_routes.each do |route|
      key = [route[:block], route[:contexts]]
      if target_index.key?(key)
        raise ReplayError, "#{moe_path}: duplicate target route identity for block=#{route[:block]}"
      end
      target_index[key] = route
    end

    predictions.each do |prediction|
      key = [prediction.demand_block, prediction.contexts]
      target = target_index[key]
      unless target
        related = target_routes.find { |route| route[:contexts] == prediction.contexts }
        if related
          raise ReplayError,
                "#{moe_path}: shadow_prediction source_route=#{prediction.source_route} targets block=#{prediction.demand_block}, observed block=#{related[:block]}"
        end
        related_identity = target_routes.find do |route|
          route[:block] == prediction.demand_block && route[:contexts].length == prediction.contexts.length &&
            route[:contexts].each_with_index.all? do |context, index|
              expected = prediction.contexts[index]
              context[2] == expected[2] && context[3] == expected[3]
            end
        end
        if related_identity
          raise ReplayError,
                "#{moe_path}: target route #{related_identity[:number]} request/cycle/row identities differ from shadow_prediction source_route=#{prediction.source_route}"
        end
        raise ReplayError,
              "#{moe_path}: missing exact target route for shadow_prediction source_route=#{prediction.source_route} block=#{prediction.demand_block}"
      end
      if target[:timestamp] <= prediction.timestamp
        raise ReplayError,
              "#{moe_path}: target route #{target[:number]} is not later than shadow_prediction source_route=#{prediction.source_route}"
      end
      unless target[:verify_rows] == prediction.verify_rows
        raise ReplayError,
              "#{moe_path}: target route #{target[:number]} verify_rows differ from shadow_prediction source_route=#{prediction.source_route}"
      end

      prediction.candidates.each_with_index do |candidate_row, index|
        candidate_row.each do |expert|
          if expert >= target[:experts]
            raise ReplayError,
                  "#{moe_path}: shadow_prediction candidate #{expert} is outside target expert range at row #{index}"
          end
        end
      end
      prediction.labels = target[:labels]
      prediction.active_rows = active_rows(prediction.contexts.length, prediction.verify_rows)

      matching_slot_routes = slot_routes.select do |route|
        route.request == prediction.request && route.block == prediction.demand_block &&
          route.cycle == prediction.cycle && route.phase == 'decode'
      end
      if matching_slot_routes.empty?
        raise ReplayError,
              "slot trace: no demand route for shadow_prediction request=#{prediction.request} block=#{prediction.demand_block} cycle=#{prediction.cycle}"
      end
      future_accesses = accesses.select do |access|
        access.request == prediction.request && access.block == prediction.demand_block &&
          access.cycle == prediction.cycle && access.phase == 'decode' &&
          access.timestamp && access.timestamp > prediction.timestamp
      end
      if future_accesses.empty?
        raise ReplayError,
              "slot trace: no timestamped causal demand after shadow_prediction request=#{prediction.request} block=#{prediction.demand_block} cycle=#{prediction.cycle}"
      end
      demand_accesses = accesses.select do |access|
        access.request == prediction.request && access.block == prediction.demand_block &&
          access.cycle == prediction.cycle && access.phase == 'decode'
      end
      actual_demand = []
      prediction.labels.each_with_index do |labels, row|
        actual_demand.concat(labels) if prediction.active_rows[row]
      end
      actual_demand = actual_demand.uniq.sort
      traced_demand = demand_accesses.map(&:expert).uniq.sort
      unless traced_demand == actual_demand
        raise ReplayError,
              "slot trace: demand experts differ from target route for request=#{prediction.request} block=#{prediction.demand_block} cycle=#{prediction.cycle} (slot=#{traced_demand.inspect}, route=#{actual_demand.inspect})"
      end
    end
    predictions
  end

  def parse_moe_routes(path)
    routes = []
    numbers = {}
    open_trace(path) do |input|
      input.each_line.with_index(1) do |line, line_number|
        row = JSON.parse(line)
        next if %w[begin end].include?(row['type'])
        fail_input(path, line_number, "unexpected MoE route trace record type #{row['type'].inspect}") unless row['type'] == 'routes'

        route = parse_moe_route(row, path, line_number)
        if numbers.key?(route[:number])
          fail_input(path, line_number, "duplicate MoE route number #{route[:number]}")
        end
        numbers[route[:number]] = true
        routes << route if route[:phase] == 'decode'
      rescue JSON::ParserError => e
        fail_input(path, line_number, "invalid JSON: #{e.message}")
      end
    end
    raise ReplayError, "#{path}: no decode MoE route records found" if routes.empty?
    routes
  rescue Zlib::Error, IOError, SystemCallError => e
    raise ReplayError, "#{path}: #{e.class}: #{e.message}"
  end

  def parse_moe_route(row, path, line)
    number = required_nonnegative_integer(row, 'number', path, line)
    timestamp = required_timestamp(row, path, line)
    block = required_nonnegative_integer(row, 'block', path, line)
    phase = row['phase']
    fail_input(path, line, 'phase must be prefill or decode') unless %w[prefill decode].include?(phase)
    rows = required_nonnegative_integer(row, 'rows', path, line)
    experts = required_nonnegative_integer(row, 'experts', path, line)
    top_k = required_nonnegative_integer(row, 'top_k', path, line)
    shared = required_nonnegative_integer(row, 'shared_slices', path, line)
    fail_input(path, line, 'rows, experts and top_k must be positive') unless rows.positive? && experts.positive? && top_k.positive?
    fail_input(path, line, 'top_k must not exceed experts') if top_k > experts
    contexts = parse_row_contexts(row, rows, path, line)
    verifies = row['verify_rows']
    unless verifies.is_a?(Array) &&
           (verifies.empty? || ((rows % VERIFY_ROWS).zero? && verifies.length == rows / VERIFY_ROWS))
      fail_input(path, line, 'verify_rows does not match route row geometry')
    end
    verifies.each_with_index do |count, index|
      fail_input(path, line, "verify_rows[#{index}] is outside 1..#{VERIFY_ROWS}") unless count.is_a?(Integer) && count.between?(1, VERIFY_ROWS)
    end
    selected = row['selected']
    expected = rows * (top_k + shared)
    unless selected.is_a?(Array) && selected.length == expected &&
           selected.all? { |expert| expert.is_a?(Integer) && expert >= 0 }
      fail_input(path, line, 'selected ids do not match rows/top_k/shared_slices')
    end
    labels = Array.new(rows) do |index|
      dynamic = selected.slice(index * (top_k + shared), top_k)
      unless dynamic.all? { |expert| expert < experts } && dynamic.uniq.length == top_k
        fail_input(path, line, "selected dynamic expert ids are invalid at row #{index}")
      end
      shared_ids = selected.slice(index * (top_k + shared) + top_k, shared)
      unless shared_ids == (0...shared).map { |slice| experts + slice }
        fail_input(path, line, "selected shared expert ids are invalid at row #{index}")
      end
      dynamic
    end
    { number: number, timestamp: timestamp, block: block, phase: phase, rows: rows,
      experts: experts, top_k: top_k, shared: shared, contexts: contexts,
      verify_rows: verifies, labels: labels }
  end

  def parse_row_contexts(row, count, path, line)
    raw = row['row_contexts']
    unless raw.is_a?(Array) && raw.length == count
      fail_input(path, line, 'row_contexts length must equal rows')
    end
    contexts = raw.map.with_index do |context, index|
      unless context.is_a?(Array) && context.length == 4 && context.all? { |value| value.is_a?(Integer) && value >= 0 }
        fail_input(path, line, "row_contexts[#{index}] must be four non-negative integers")
      end
      context
    end
    fail_input(path, line, 'row_contexts contains duplicate row identities') unless contexts.uniq.length == count
    contexts
  end

  def active_rows(count, verify_rows)
    return Array.new(count, true) if verify_rows.empty?

    Array.new(count) { |index| (index % VERIFY_ROWS) < verify_rows[index / VERIFY_ROWS] }
  end

  def actual_predictions(predictions)
    protected = Hash.new { |hash, key| hash[key] = {} }
    predictions.each do |prediction|
      prediction.candidates.each_with_index do |candidate_row, row|
        next unless prediction.active_rows[row]

        candidate_row.each do |expert|
          key = [prediction.demand_block, expert]
          old_timestamp = protected[[prediction.cycle, prediction.demand_block]][key]
          protected[[prediction.cycle, prediction.demand_block]][key] =
            old_timestamp ? [old_timestamp, prediction.timestamp].min : prediction.timestamp
        end
      end
    end
    protected
  end

  def actual_prediction_stats(predictions)
    candidate_count = 0
    actual_count = 0
    hits = 0
    active_row_count = 0
    predictions.each do |prediction|
      prediction.candidates.each_with_index do |candidate_row, row|
        next unless prediction.active_rows[row]

        active_row_count += 1
        actual = prediction.labels.fetch(row)
        candidate_count += candidate_row.length
        actual_count += actual.length
        hits += (candidate_row & actual).length
      end
    end
    {
      prediction_events: predictions.length,
      active_rows: active_row_count,
      candidate_expert_rows: candidate_count,
      actual_expert_rows: actual_count,
      matched_expert_rows: hits,
      recall: actual_count.zero? ? nil : hits.to_f / actual_count,
      precision: candidate_count.zero? ? nil : hits.to_f / candidate_count,
      note: 'actual candidate-to-route recall/precision by active row; not byte-weighted'
    }
  end

  def run_request(request_id, accesses, protected_by_cycle, l1_slots, l2_slots, slot_bytes, phase)
    blocks = accesses.map(&:block).uniq
    l1 = blocks.to_h { |block| [block, LRU.new(l1_slots)] }
    l2 = LRU.new(l2_slots)
    counters = Hash.new(0)

    accesses.each do |access|
      scored = phase == 'all' || access.phase == phase
      counters[:state_warmup_accesses] += 1 unless scored
      counters[:simulated_accesses] += 1
      key = [access.block, access.expert]
      block_l1 = l1.fetch(access.block)
      if block_l1.hit?(key)
        counters[:l1_hits] += 1 if scored
        next
      end

      counters[:l1_misses] += 1 if scored
      if l2.include?(key)
        l2.delete(key)
        counters[:l2_hits] += 1 if scored
      else
        counters[:ssd_misses] += 1 if scored
      end

      victim, = block_l1.insert(key)
      next unless victim

      counters[:l1_evictions] += 1 if scored
      protected = protected_by_cycle.fetch([access.cycle, access.block], {}).each_with_object({}) do |(candidate, available_at), visible|
        if available_at == :always || (access.timestamp && available_at < access.timestamp)
          visible[candidate] = true
        end
      end
      evicted, incoming_dropped = l2.insert(victim, protected_keys: protected)
      counters[:l2_evictions] += 1 if evicted && scored
      counters[:protected_insert_drops] += 1 if incoming_dropped && scored
    end

    scored_accesses = counters[:l1_hits] + counters[:l1_misses]
    block_count = blocks.length
    {
      request: request_id,
      blocks: block_count,
      scored_accesses: scored_accesses,
      simulated_accesses: counters[:simulated_accesses],
      state_warmup_accesses: counters[:state_warmup_accesses],
      l1_hits: counters[:l1_hits],
      l1_misses: counters[:l1_misses],
      l2_hits: counters[:l2_hits],
      ssd_misses: counters[:ssd_misses],
      l1_evictions: counters[:l1_evictions],
      l2_evictions: counters[:l2_evictions],
      protected_insert_drops: counters[:protected_insert_drops],
      l1_bytes: block_count * l1_slots * slot_bytes,
      l2_bytes: l2_slots * slot_bytes,
      total_cache_bytes: (block_count * l1_slots + l2_slots) * slot_bytes,
      ssd_bytes_estimate: counters[:ssd_misses] * slot_bytes,
      l2_hit_rate_of_l1_misses: counters[:l1_misses].zero? ? nil :
        counters[:l2_hits].to_f / counters[:l1_misses]
    }
  end

  def synthetic_predictions(cycle_sets, block_universe, coverage, precision, seed)
    rng = Random.new(seed)
    protected = Hash.new { |hash, key| hash[key] = {} }
    cycle_sets.each do |(request, block, cycle), _current_experts|
      next_experts = cycle_sets[[request, block, cycle + 1]]
      next if next_experts.nil? || next_experts.empty?

      actual = next_experts.uniq
      true_count = (actual.length * coverage).round
      true_candidates = actual.sample(true_count, random: rng)
      false_count = precision == 1.0 || true_count.zero? ? 0 :
        (true_count * (1.0 - precision) / precision).round
      pool = block_universe.fetch([request, block], {}).keys - actual
      if false_count > pool.length
        raise ReplayError,
              "synthetic precision needs #{false_count} false experts but request=#{request} block=#{block} has only #{pool.length} observed candidates"
      end
      false_candidates = pool.sample(false_count, random: rng)
      target = protected[[cycle, block]]
      (true_candidates + false_candidates).each { |expert| target[[block, expert]] = :always }
    end
    protected
  end

  def aggregate_results(results)
    numeric = %i[scored_accesses simulated_accesses state_warmup_accesses l1_hits l1_misses
                 l2_hits ssd_misses l1_evictions l2_evictions protected_insert_drops ssd_bytes_estimate]
    numeric.to_h { |key| [key, results.sum { |row| row.fetch(key) }] }
  end

  def validate_options!(l1_slots, l2_slots, slot_bytes, request, phase, coverage, precision, seed)
    raise ReplayError, 'l1_slots must be a positive integer' unless l1_slots.is_a?(Integer) && l1_slots.positive?
    raise ReplayError, 'l2_slots must be a non-negative integer' unless l2_slots.is_a?(Integer) && l2_slots >= 0
    raise ReplayError, 'slot_bytes must be a positive integer' unless slot_bytes.is_a?(Integer) && slot_bytes.positive?
    raise ReplayError, 'request must be a non-empty id or "all"' unless request.is_a?(String) && !request.empty?
    raise ReplayError, 'phase must be prefill, decode, or all' unless %w[prefill decode all].include?(phase)
    if coverage.nil? != precision.nil?
      raise ReplayError, 'coverage and precision must be supplied together'
    end
    if !coverage.nil?
      raise ReplayError, 'coverage must be finite and between 0 and 1' unless coverage.finite? && coverage.between?(0.0, 1.0)
      raise ReplayError, 'precision must be finite and in (0, 1]' unless precision.finite? && precision.positive? && precision <= 1.0
    end
    raise ReplayError, 'seed must be an integer' unless seed.is_a?(Integer)
  end

  def route_context(routes, key, path, line)
    routes[key] || fail_input(path, line, "route event without route_begin (request=#{key[0]} route=#{key[1]})")
  end

  def check_context_fields(row, context, path, line)
    { 'block' => context.block, 'cycle' => context.cycle }.each do |field, expected|
      next unless row.key?(field)
      fail_input(path, line, "#{field} does not match route_begin") unless row[field] == expected
    end
    if row.key?('phase') && row['phase'] != context.phase
      fail_input(path, line, 'phase does not match route_begin')
    end
  end

  def required_scalar(row, field, path, line)
    value = row[field]
    unless value.is_a?(String) || value.is_a?(Integer)
      fail_input(path, line, "#{field} must be a string or integer")
    end
    value
  end

  def required_nonnegative_integer(row, field, path, line)
    value = row[field]
    unless value.is_a?(Integer) && value >= 0
      fail_input(path, line, "#{field} must be a non-negative integer")
    end
    value
  end

  def required_timestamp(row, path, line)
    value = row['timestamp_ns']
    unless value.is_a?(Integer) && value.positive?
      fail_input(path, line, 'timestamp_ns must be a positive integer')
    end
    value
  end

  def optional_timestamp(row, path, line)
    return nil unless row.key?('timestamp_ns')

    required_timestamp(row, path, line)
  end

  def open_trace(path)
    if path.to_s.end_with?('.gz')
      Zlib::GzipReader.open(path) { |gzip| yield gzip }
    else
      File.open(path, 'rb') { |file| yield file }
    end
  end
  private_class_method :open_trace

  def fail_input(path, line, message)
    raise ReplayError, "#{path}:#{line}: #{message}"
  end
  private_class_method :fail_input
end

if $PROGRAM_NAME == __FILE__
  options = { request: 'all', phase: 'decode', coverage: nil, precision: nil, seed: 42, moe_routes: nil }
  parser = OptionParser.new do |opts|
    opts.banner = 'Usage: iq3_two_tier_replay.rb SLOT_TRACE.jsonl[.gz] --l1-slots N --l2-slots N --slot-bytes N [options]'
    opts.on('--l1-slots N', Integer, 'L1 slots per block (required; >0)') { |v| options[:l1_slots] = v }
    opts.on('--l2-slots N', Integer, 'Global L2 slots (required; >=0)') { |v| options[:l2_slots] = v }
    opts.on('--slot-bytes N', Integer, 'Logical bytes per expert slot (required; >0)') { |v| options[:slot_bytes] = v }
    opts.on('--request ID', 'Request id to score, or all (default: all)') { |v| options[:request] = v }
    opts.on('--phase NAME', %w[prefill decode all], 'Phase to score; all phases warm cache (default: decode)') { |v| options[:phase] = v }
    opts.on('--coverage FLOAT', Float, 'Synthetic next-cycle coverage (requires --precision)') { |v| options[:coverage] = v }
    opts.on('--precision FLOAT', Float, 'Synthetic predictor precision (requires --coverage)') { |v| options[:precision] = v }
    opts.on('--seed N', Integer, 'Synthetic predictor seed (default: 42)') { |v| options[:seed] = v }
    opts.on('--moe-routes PATH', 'MoE routes trace for exact shadow_prediction joins (mutually exclusive with synthetic mode)') { |v| options[:moe_routes] = v }
    opts.on('-h', '--help', 'Show help') { puts opts; exit 0 }
  end

  begin
    parser.parse!
    raise IQ3TwoTierReplay::ReplayError, parser.to_s unless ARGV.length == 1
    %i[l1_slots l2_slots slot_bytes].each do |field|
      raise IQ3TwoTierReplay::ReplayError, "--#{field.to_s.tr('_', '-')} is required" unless options.key?(field)
    end
    result = IQ3TwoTierReplay.replay(path: ARGV.fetch(0), **options)
    puts JSON.pretty_generate(result)
  rescue OptionParser::ParseError, IQ3TwoTierReplay::ReplayError, IQ3TraceValidate::InvalidTrace => e
    warn e.message
    exit 2
  end
end
