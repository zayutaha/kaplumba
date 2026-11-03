#!/usr/bin/env ruby
# frozen_string_literal: true

# Byte-weighted, causal upper-bound screen for DFlash row shortlists. The pair
# file is emitted by Splash's validated expert_predictor_join.rb. Source bytes
# are deduplicated ExpertSlotTrace read extents, not physical-device traffic.

require 'json'
require 'optparse'
require 'zlib'

module IQ3ColdByteTransfer
  class Error < StandardError; end
  U32_MAX = (1 << 32) - 1
  MAX_LINE = 16 * 1024 * 1024

  module_function

  def open_text(path)
    io = File.open(path, 'rb')
    if path.end_with?('.gz')
      io.close
      Zlib::GzipReader.open(path)
    else
      io
    end
  end

  def each_json(path, label)
    io = open_text(path)
    line_number = 0
    while (line = io.gets(MAX_LINE + 1))
      line_number += 1
      raise Error, "#{label}: line #{line_number} exceeds #{MAX_LINE} bytes" if line.bytesize > MAX_LINE
      raise Error, "#{label}: line #{line_number} lacks newline" unless line.end_with?("\n")
      begin
        record = JSON.parse(line)
      rescue JSON::ParserError => e
        raise Error, "#{label}: line #{line_number}: #{e.message}"
      end
      yield record, line_number
    end
  ensure
    io&.close
  end

  def integer(value, label, min: 0, max: U32_MAX)
    raise Error, "#{label} is outside #{min}..#{max}" unless value.is_a?(Integer) && value.between?(min, max)
    value
  end

  def float_score(bits)
    integer(bits, 'score bit pattern', max: U32_MAX)
    value = [bits].pack('L<').unpack1('e')
    raise Error, 'score bit pattern is nonfinite' unless value.finite?
    value
  end

  def parse_pairs(path)
    pairs = []
    each_json(path, 'joined pairs') do |r, line|
      raise Error, "joined pairs line #{line}: expected pair record" unless r.is_a?(Hash) && r['type'] == 'pair' && r['schema'] == 1
      raise Error, "joined pairs line #{line}: noncontiguous pair number" unless r['number'] == pairs.length + 1
      block = integer(r['demand_block'], 'demand block')
      time = integer(r['feature_timestamp_ns'], 'feature timestamp', min: 1, max: (1 << 64) - 1)
      demand_time = integer(r['demand_timestamp_ns'], 'demand timestamp', min: 1, max: (1 << 64) - 1)
      raise Error, "joined pair #{r['number']}: feature time does not precede demand route" unless time < demand_time
      experts = integer(r['experts'], 'experts', min: 1, max: 65_536)
      rows = r['rows']
      raise Error, "joined pair #{r['number']}: rows must be a nonempty array" unless rows.is_a?(Array) && !rows.empty?
      parsed_rows = rows.map do |row|
        raise Error, "joined pair #{r['number']}: malformed row" unless row.is_a?(Hash)
        raise Error, "joined pair #{r['number']}: invalid active flag" unless [true, false].include?(row['active'])
        request = row['request_id']
        raise Error, "joined pair #{r['number']}: invalid request id" unless request.is_a?(Integer) && request.positive?
        cycle = integer(row['cycle'], 'cycle')
        scores = row['score_bits']
        labels = row['labels']
        unless scores.is_a?(Array) && scores.length == experts && labels.is_a?(Array) && !labels.empty?
          raise Error, "joined pair #{r['number']}: score/label geometry differs"
        end
        scores.each { |bits| float_score(bits) }
        labels.each { |e| integer(e, 'route label', max: experts - 1) }
        lane = integer(row['lane'], 'lane', max: 63)
        position = integer(row['logical_position'], 'logical position', max: (1 << 64) - 1)
        {active: row['active'], request: request.to_s, cycle: cycle, lane: lane,
         position: position, scores: scores, labels: labels.uniq}
      end
      raise Error, "joined pair #{r['number']}: no active rows" unless parsed_rows.any? { |row| row[:active] }
      pairs << {number: r['number'], block: block, feature_ns: time, demand_ns: demand_time,
                experts: experts, rows: parsed_rows}
    end
    raise Error, 'joined pair trace is empty' if pairs.empty?
    pairs
  end

  # Read the complete slot trace once. Keep only pool geometry, misses, unique
  # source extents and the residency state needed at feature timestamps.
  def parse_slots(path, pairs, max_k)
    # Pre-index eventual miss keys solely to audit residency at feature time.
    future_misses = Hash.new { |h, k| h[k] = {} }
    each_json(path, 'slot trace prepass') do |r, _line|
      next unless r['type'] == 'event' && r['kind'] == 'route_miss'
      key = [r['request'].to_s, r['cycle'], r['block']]
      future_misses[key][[r['block'], r['pool'], r['expert']]] = true
    end
    cycle_history = {}
    pairs.each do |pair|
      pair[:rows].select { |row| row[:active] }.group_by do |row|
        [pair[:block], row[:request], row[:cycle], row[:lane]]
      end.each do |key, rows|
        entry = cycle_history[key] ||= {counts: Hash.new(0), demand_ns: pair[:demand_ns]}
        raise Error, "conflicting route times for cycle history #{key.inspect}" unless entry[:demand_ns] == pair[:demand_ns]
        rows.each do |row|
          row[:labels].each { |expert| entry[:counts][expert] += 1 }
        end
      end
    end
    queries = []
    pairs.each do |pair|
      rows = pair[:rows].select { |row| row[:active] }
      ranked = rows.map do |row|
        row[:scores].each_with_index.sort_by { |(bits, expert)| [-float_score(bits), expert] }
               .take(max_k).map(&:last)
      end
      lane_groups = rows.group_by { |row| [row[:request], row[:cycle], row[:lane]] }
      votes = Hash.new(0)
      history_valid = !lane_groups.empty?
      lane_groups.each_key do |request, cycle, lane|
        if cycle.zero?
          history_valid = false
          next
        end
        prior = cycle_history[[pair[:block], request, cycle - 1, lane]]
        unless prior && prior[:demand_ns] < pair[:feature_ns]
          history_valid = false
          next
        end
        prior[:counts].each { |expert, count| votes[expert] += count }
      end
      queries << {pair: pair, rows: rows, ranked: ranked,
                  history_ranked: history_valid && !votes.empty? ? votes.sort_by { |expert, count| [-count, expert] }.map(&:first) : nil}
    end
    queries.sort_by! { |q| [q[:pair][:feature_ns], q[:pair][:number]] }

    block_pools = Hash.new { |h, k| h[k] = [] }
    misses = Hash.new { |h, k| h[k] = {} }
    route_phases = {}
    extent_sizes = {}
    extent_conflicts = {}
    resident = {}
    inflight_counts = Hash.new(0)
    snapshots = {}
    query_index = 0
    event_count = 0
    footer = nil
    previous_timestamp = nil
    ended = false

    each_json(path, 'slot trace') do |r, line|
      raise Error, "slot trace line #{line}: expected object" unless r.is_a?(Hash)
      case r['type']
      when 'begin'
        raise Error, 'slot trace must start with version-1 begin record' unless line == 1 && r['version'] == 1
      when 'event'
        raise Error, 'slot trace has records after its footer' if ended
        event_count += 1
        ts = integer(r['timestamp_ns'], 'slot timestamp', min: 1, max: (1 << 64) - 1)
        raise Error, 'slot timestamps are not monotonic' if previous_timestamp && ts < previous_timestamp
        previous_timestamp = ts
        while query_index < queries.length && queries[query_index][:pair][:feature_ns] <= ts
          q = queries[query_index]
          candidate_ids = q[:ranked].flatten
          candidate_ids += q[:history_ranked] if q[:history_ranked]
          candidate_ids = candidate_ids.uniq
          keys = candidate_ids.flat_map do |expert|
            (block_pools[q[:pair][:block]] || []).map { |pool| [q[:pair][:block], pool, expert] }
          end
          # Include all eventual misses, not only predicted candidates, so
          # residency at feature time is measured for the denominator too.
          q[:rows].each do |row|
            future_misses[[row[:request], row[:cycle], q[:pair][:block]]].each_key { |key| keys << key }
          end
          keys.uniq!
          snapshots[q[:pair][:number]] = {
            resident: keys.select { |key| resident[key] }.to_h { |key| [key, true] },
            inflight: keys.select { |key| inflight_counts[key].positive? }.to_h { |key| [key, true] }
          }
          query_index += 1
        end
        kind = r['kind']
        case kind
        when 'pool_init'
          pool = integer(r['pool'], 'pool')
          blocks = r['blocks']
          raise Error, 'pool_init blocks must be a nonempty array' unless blocks.is_a?(Array) && !blocks.empty?
          blocks.each do |block|
            block = integer(block, 'pool block')
            block_pools[block] << pool unless block_pools[block].include?(pool)
          end
        when 'route_miss'
          route = integer(r['route'], 'miss route')
          next unless route_phases[route] == 'decode'
          block = integer(r['block'], 'miss block')
          pool = integer(r['pool'], 'miss pool')
          expert = integer(r['expert'], 'miss expert', max: 65_535)
          request = r['request'].to_s
          cycle = integer(r['cycle'], 'miss cycle')
          key = [request, cycle, block]
          miss_key = [block, pool, expert]
          old = misses[key][miss_key]
          misses[key][miss_key] = ts if old.nil? || ts < old
        when 'route_begin'
          route = integer(r['route'], 'route id')
          phase = r['phase']
          raise Error, 'route_begin phase is invalid' unless %w[prefill decode].include?(phase)
          raise Error, "duplicate route_begin id #{route}" if route_phases.key?(route)
          route_phases[route] = phase
        when 'slot_claim'
          block = integer(r['block'], 'claim block')
          pool = integer(r['pool'], 'claim pool')
          expert = integer(r['expert'], 'claim expert', max: 65_535)
          evicted_block = r['evicted_block']
          evicted_expert = r['evicted_expert']
          if evicted_block.is_a?(Integer) && evicted_expert.is_a?(Integer) && evicted_block >= 0 && evicted_expert >= 0
            resident.delete([evicted_block, pool, evicted_expert])
          end
          resident.delete([block, pool, expert])
        when 'slot_published'
          resident[[integer(r['block'], 'published block'), integer(r['pool'], 'published pool'),
                    integer(r['expert'], 'published expert', max: 65_535)]] = true
        when 'read_start', 'read_finish'
          block = integer(r['block'], 'read block')
          pool = integer(r['pool'], 'read pool')
          first = integer(r['expert_first'], 'read expert first', max: 65_535)
          count = integer(r['expert_count'], 'read expert count', min: 1, max: 65_536)
          projection = integer(r['projection'], 'read projection', max: 65_535)
          piece = integer(r['piece_from'], 'read piece offset', max: (1 << 64) - 1)
          bytes = integer(r['bytes'], 'read extent bytes', min: 1, max: (1 << 64) - 1)
          raise Error, 'read extent expert range exceeds ID bound' if first + count - 1 > 65_535
          if kind == 'read_start'
            (first...(first + count)).each do |expert|
              key = [block, pool, expert, projection, piece]
              if (bytes % count) != 0
                extent_conflicts[key] = true
              else
                per_expert = bytes / count
                if extent_sizes.key?(key) && extent_sizes[key] != per_expert
                  extent_conflicts[key] = true
                else
                  extent_sizes[key] = per_expert
                end
              end
              inflight_counts[[block, pool, expert]] += 1
            end
          else
            (first...(first + count)).each do |expert|
              key = [block, pool, expert]
              inflight_counts[key] -= 1
              raise Error, 'read_finish has no matching read_start' if inflight_counts[key].negative?
            end
          end
        end
      when 'end'
        raise Error, 'slot trace has more than one footer' if ended
        ended = true
        footer = r
      else
        raise Error, "slot trace line #{line}: unsupported record type #{r['type'].inspect}"
      end
    end
    raise Error, 'slot trace footer is missing or truncated' unless footer && footer['truncated'] == false && footer['events'] == event_count
    raise Error, 'slot trace is missing a predictor feature timestamp' unless query_index == queries.length
    block_pools.each do |block, pools|
      raise Error, "block #{block} maps to multiple pools" unless pools.length == 1
    end
    raise Error, 'a demanded block has no pool mapping' if misses.values.flat_map(&:keys).any? { |block, _pool, _expert| block_pools[block].empty? }
    byte_sizes = Hash.new(0)
    byte_conflicts = {}
    extent_sizes.each do |(block, pool, expert, _projection, _piece), bytes|
      key = [block, pool, expert]
      byte_sizes[key] += bytes
      byte_conflicts[key] = true if extent_conflicts[[block, pool, expert, _projection, _piece]]
    end
    extent_conflicts.each_key { |block, pool, expert, _projection, _piece| byte_conflicts[[block, pool, expert]] = true }
    {block_pools: block_pools, misses: misses, byte_sizes: byte_sizes, byte_conflicts: byte_conflicts,
      snapshots: snapshots, queries: queries, event_count: event_count}
  end

  def source_bytes(byte_sizes, conflicts, block_pool, block, expert)
    # Pinned model native payload by pool. No alignment or device-byte claim.
    sizes = [2176000, 1510400, 1971200, 1715200, 2329600, 1868800, 2662400]
    pool = block_pool.fetch(block).first
    raise Error, 'unknown pool geometry' unless pool.is_a?(Integer) && sizes[pool]
    sizes[pool]
  end

  def empty_stats
    {transitions: 0, actual_miss_keys: 0, known_miss_bytes: 0, unknown_miss_keys: 0,
     actionable_miss_keys: 0, actionable_known_miss_keys: 0, actionable_unknown_miss_keys: 0,
     actionable_miss_bytes: 0, matched_miss_keys: 0, matched_miss_bytes: 0,
     proposed_cold_keys: 0, proposed_cold_bytes: 0, unknown_candidate_keys: 0,
     candidate_id_count: 0, resident_then_missed_keys: 0, resident_then_missed_bytes: 0,
     resident_then_missed_unknown_keys: 0, inflight_then_missed_keys: 0,
     inflight_then_missed_bytes: 0, inflight_then_missed_unknown_keys: 0}
  end

  def score_policy(stats, pair, row_candidates, misses, known_sizes, snapshot, block_pools, byte_sizes, byte_conflicts)
    stats[:transitions] += 1
    stats[:actual_miss_keys] += misses.length
    stats[:known_miss_bytes] += known_sizes.values.sum
    stats[:unknown_miss_keys] += misses.length - known_sizes.length
    pool = block_pools.fetch(pair[:block]).first
    candidate_keys = row_candidates.flatten.uniq.map { |expert| [pair[:block], pool, expert] }
    stats[:candidate_id_count] += candidate_keys.length
    candidate_keys.each do |candidate|
      next unless misses.key?(candidate)
      bytes = known_sizes[candidate]
      if snapshot[:resident][candidate]
        if bytes
          stats[:resident_then_missed_keys] += 1
          stats[:resident_then_missed_bytes] += bytes
        else
          stats[:resident_then_missed_unknown_keys] += 1
        end
      elsif snapshot[:inflight][candidate]
        if bytes
          stats[:inflight_then_missed_keys] += 1
          stats[:inflight_then_missed_bytes] += bytes
        else
          stats[:inflight_then_missed_unknown_keys] += 1
        end
      end
    end
    cold_candidates = candidate_keys.reject { |key| snapshot[:resident][key] || snapshot[:inflight][key] }
    actionable = misses.reject { |key, _ts| snapshot[:resident][key] || snapshot[:inflight][key] }
    stats[:actionable_miss_keys] += actionable.length
    actionable.each_key do |key|
      bytes = known_sizes[key]
      unless bytes
        stats[:actionable_unknown_miss_keys] += 1
        next
      end
      stats[:actionable_known_miss_keys] += 1
      stats[:actionable_miss_bytes] += bytes
      if cold_candidates.include?(key)
        stats[:matched_miss_keys] += 1
        stats[:matched_miss_bytes] += bytes
      end
    end
    cold_candidates.each do |candidate|
      bytes = source_bytes(byte_sizes, byte_conflicts, block_pools, candidate[0], candidate[2])
      if bytes
        stats[:proposed_cold_keys] += 1
        stats[:proposed_cold_bytes] += bytes
      else
        stats[:unknown_candidate_keys] += 1
      end
    end
  end

  def evaluate(pairs_path, slots_path, top_ks: [1, 2, 4, 8, 10])
    top_ks = top_ks.map { |k| integer(k, 'top-k', min: 1, max: 64) }.uniq.sort
    max_k = [top_ks.max, 10].max
    pairs = parse_pairs(pairs_path)
    data = parse_slots(slots_path, pairs, max_k)
    report = top_ks.to_h { |k| [k, empty_stats] }
    paired = top_ks.to_h { |k| [k, {dflash: empty_stats, history: empty_stats}] }
    history_missing_transitions = 0

    data[:queries].each do |q|
      pair = q[:pair]
      snapshot = data[:snapshots].fetch(pair[:number])
      misses = {}
      q[:rows].each do |row|
        key = [row[:request], row[:cycle], pair[:block]]
        data[:misses].fetch(key, {}).each do |miss_key, ts|
          raise Error, "pair #{pair[:number]} feature timestamp does not precede its route miss" if ts <= pair[:feature_ns]
          misses[miss_key] = ts
        end
      end
      sizes = {}
      misses.each_key do |miss_key|
        bytes = source_bytes(data[:byte_sizes], data[:byte_conflicts], data[:block_pools], miss_key[0], miss_key[2])
        sizes[miss_key] = bytes if bytes
      end
      top_ks.each do |k|
        candidates = q[:ranked].map { |ranked| ranked.take(k) }
        score_policy(report[k], pair, candidates, misses, sizes, snapshot, data[:block_pools],
                     data[:byte_sizes], data[:byte_conflicts])
      end
      if q[:history_ranked]
        top_ks.each do |k|
          dflash_candidates = q[:ranked].map { |ranked| ranked.take(k) }
          unique_budget = dflash_candidates.flatten.uniq.length
          history_candidates = [q[:history_ranked].take(unique_budget)]
          score_policy(paired[k][:dflash], pair, dflash_candidates, misses, sizes, snapshot,
                       data[:block_pools], data[:byte_sizes], data[:byte_conflicts])
          score_policy(paired[k][:history], pair, history_candidates, misses, sizes, snapshot,
                       data[:block_pools], data[:byte_sizes], data[:byte_conflicts])
        end
      else
        history_missing_transitions += 1
      end
    end
    summarize = lambda do |stats|
      stats.merge('byte_recall' => ratio(stats[:matched_miss_bytes], stats[:actionable_miss_bytes]),
                  'known_size_byte_precision' => ratio(stats[:matched_miss_bytes], stats[:proposed_cold_bytes]),
                  'actionable_miss_size_key_coverage' => ratio(stats[:actionable_known_miss_keys], stats[:actionable_miss_keys]),
                  'candidate_size_key_coverage' => ratio(stats[:proposed_cold_keys], stats[:proposed_cold_keys] + stats[:unknown_candidate_keys]))
    end
    {
      'schema' => 1,
      'measurement' => 'causal trace replay upper bound; not realized savings, physical SSD bytes, or throughput',
      'pair_count' => pairs.length,
      'complete_slot_event_count' => data[:queries].empty? ? 0 : data[:event_count],
      'top_k' => report.transform_keys(&:to_s).transform_values { |s| summarize.call(s) },
      'equal_budget_history_comparison' => {
        'missing_or_noncausal_history_transitions' => history_missing_transitions,
        'by_row_top_k' => paired.transform_keys(&:to_s).transform_values do |policy|
          {'comparable_transitions' => policy[:dflash][:transitions],
           'dflash' => summarize.call(policy[:dflash]),
           'previous_cycle_same_layer_history' => summarize.call(policy[:history])}
        end
      }
    }
  end

  def ratio(numerator, denominator)
    denominator.positive? ? numerator.to_f / denominator : nil
  end
end

if $PROGRAM_NAME == __FILE__
  options = {top_ks: [1, 2, 4, 8, 10]}
  parser = OptionParser.new do |opts|
    opts.banner = 'usage: iq3_cold_byte_transfer.rb PAIRS.jsonl SLOT_TRACE.jsonl[.gz] [--top-k 1,2,4]'
    opts.on('--top-k LIST', 'comma-separated row-wise shortlist sizes') do |value|
      options[:top_ks] = value.split(',').map { |item| Integer(item, 10) }
    end
  end
  begin
    parser.parse!
    raise IQ3ColdByteTransfer::Error, parser.banner unless ARGV.length == 2
    puts JSON.pretty_generate(IQ3ColdByteTransfer.evaluate(ARGV[0], ARGV[1], **options))
  rescue ArgumentError, IQ3ColdByteTransfer::Error, Zlib::GzipFile::Error => e
    warn "iq3_cold_byte_transfer: #{e.message}"
    exit 2
  end
end
