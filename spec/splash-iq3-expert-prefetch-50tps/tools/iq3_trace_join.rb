#!/usr/bin/env ruby
# frozen_string_literal: true

# Offline join for the bounded Splash decode, selector-hidden, and MoE route
# JSONL traces. A successful join establishes identity and payload agreement;
# it does not establish feature availability or causal training eligibility.
require 'json'
require 'optparse'

module IQ3TraceJoin
  module_function

  VERIFY_ROWS = 8
  PROPOSAL_TOKENS = 7
  SELECTOR_RANK = 256
  MAXIMUM_BATCH_WIDTH = 4
  UINT32_MAX = 0xffff_ffff
  UINT64_MAX = 0xffff_ffff_ffff_ffff
  WARMUP_MIN = UINT64_MAX - 1024

  def error!(path, message)
    raise "#{path}: #{message}"
  end

  def uint(value, name, path, max: UINT64_MAX, allow_decimal_string: false, positive: false)
    if allow_decimal_string && value.is_a?(String) && value.match?(/\A\d+\z/)
      value = Integer(value, 10)
    end
    valid = value.is_a?(Integer) && value >= (positive ? 1 : 0) && value <= max
    error!(path, "invalid #{name}") unless valid
    value
  end

  def array(value, name, path, length: nil)
    error!(path, "invalid #{name} array") unless value.is_a?(Array) && (!length || value.length == length)
    value
  end

  def uint_array(value, name, path, length: nil, max: UINT32_MAX)
    array(value, name, path, length: length).each_with_index.map do |item, index|
      uint(item, "#{name}[#{index}]", path, max: max)
    end
  end

  def read_bounded_trace(path, counter)
    if File.size(path).positive?
      File.open(path, 'rb') do |file|
        file.seek(-1, IO::SEEK_END)
        error!(path, 'trace ends with an incomplete JSONL record') unless file.read(1) == "\n"
      end
    end
    records = File.readlines(path, chomp: true).each_with_index.map do |line, index|
      begin
        JSON.parse(line)
      rescue JSON::ParserError => error
        error!(path, "line #{index + 1}: malformed JSON: #{error.message}")
      end
    end
    error!(path, 'empty trace') if records.empty?
    error!(path, 'trace records must be objects') unless records.all? { |record| record.is_a?(Hash) }
    begin_record, end_record = records.first, records.last
    error!(path, 'missing begin record') unless begin_record['type'] == 'begin' && begin_record['version'] == 1
    error!(path, 'missing end record (incomplete trace)') unless end_record['type'] == 'end'
    data = records[1...-1]
    error!(path, 'truncated trace cannot be joined') if data.any? { |record| record['type'] == 'truncated' } || end_record['truncated'] == true
    count = uint(end_record[counter], "end #{counter} count", path)
    dropped = uint(end_record['dropped'], 'end dropped count', path)
    error!(path, "invalid #{counter} count") unless count == data.length
    error!(path, 'dropped records in complete trace') unless dropped.zero?
    error!(path, 'end record marks trace truncated') unless end_record['truncated'] == false
    [data, end_record]
  rescue Errno::ENOENT, Errno::EACCES => error
    raise "#{path}: #{error.message}"
  end

  def request_id(value, path)
    uint(value, 'request id', path, max: UINT64_MAX, allow_decimal_string: true, positive: true)
  end

  def decode_request_id(value, path)
    error!(path, 'decode request id must be a decimal string') unless value.is_a?(String) && value.match?(/\A\d+\z/)
    request_id(value, path)
  end

  def identity(request, cycle, lane, position)
    [request, cycle, lane, position].freeze
  end

  def base_identity(request, cycle, position)
    [request, cycle, position].freeze
  end

  def decode_cycles(path)
    records, = read_bounded_trace(path, 'cycles')
    seen_cycle = {}
    seen_identity = {}
    records.each_with_index.map do |row, index|
      error!(path, "record #{index}: expected cycle") unless row['type'] == 'cycle'
      request = decode_request_id(row['request'], path)
      cycle = uint(row['cycle'], 'cycle', path)
      moe_cycle = uint(row['moe_cycle'], 'moe_cycle', path)
      position = uint(row['position'], 'position', path)
      verified = uint(row['verified'], 'verified rows', path, max: VERIFY_ROWS, positive: true)
      retained = uint(row['retained'], 'retained rows', path, max: VERIFY_ROWS, positive: true)
      accepted = uint(row['accepted'], 'accepted proposals', path, max: PROPOSAL_TOKENS)
      error!(path, 'retained rows exceed verified rows') if retained > verified
      error!(path, 'decode position overflows verified rows') if position > UINT64_MAX - (verified - 1)
      inputs = uint_array(row['input'], 'input', path, length: VERIFY_ROWS, max: UINT32_MAX)
      proposals = uint_array(row['proposals'], 'proposals', path, length: PROPOSAL_TOKENS, max: UINT32_MAX)
      (1...verified).each do |row_index|
        error!(path, "cycle #{cycle} input/proposal mismatch at row #{row_index}") unless inputs[row_index] == proposals[row_index - 1]
      end
      key = base_identity(request, moe_cycle, position)
      error!(path, "duplicate decode identity #{key.inspect}") if seen_identity[key]
      seen_identity[key] = true
      cycle_key = [request, cycle]
      error!(path, "duplicate decode cycle #{cycle} for request #{request}") if seen_cycle[cycle_key]
      seen_cycle[cycle_key] = true
      { request: request, cycle: cycle, moe_cycle: moe_cycle, position: position,
        verified: verified, retained: retained, accepted: accepted,
        inputs: inputs, proposals: proposals, warmup: request >= WARMUP_MIN }
    end.tap do |cycles|
      per_request = cycles.reject { |cycle| cycle[:warmup] }.group_by { |cycle| cycle[:request] }
      per_request.each do |request, members|
        members.each_with_index do |cycle, index|
          error!(path, "nonsequential decode cycle for request #{request}") unless cycle[:cycle] == index
        end
      end
    end
  end

  def selector_cycles(path)
    records, = read_bounded_trace(path, 'cycles')
    event_ids = []
    seen_base = {}
    records.each_with_index.map do |row, index|
      error!(path, "record #{index}: expected selector_hidden") unless row['type'] == 'selector_hidden'
      event = uint(row['event'], 'event', path)
      event_ids << event
      request = request_id(row['request'], path)
      moe_cycle = uint(row['moe_cycle'], 'moe_cycle', path)
      lane = uint(row['lane'], 'lane', path, max: MAXIMUM_BATCH_WIDTH - 1)
      position = uint(row['position'], 'position', path)
      verify_rows = uint(row['verify_rows'], 'verify rows', path, max: VERIFY_ROWS, positive: true)
      retained_rows = uint(row['retained_rows'], 'retained rows', path, max: VERIFY_ROWS, positive: true)
      error!(path, 'retained rows exceed verify rows') if retained_rows > verify_rows
      error!(path, 'selector position overflows verify rows') if position > UINT64_MAX - (verify_rows - 1)
      selector_rank = uint(row['selector_rank'], 'selector rank', path, max: SELECTOR_RANK, positive: true)
      error!(path, "cycle #{moe_cycle} selector rank mismatch") unless selector_rank == SELECTOR_RANK
      proposals = uint_array(row['proposals'], 'proposals', path, length: PROPOSAL_TOKENS, max: UINT32_MAX)
      rows = array(row['rows'], 'rows', path, length: verify_rows)
      row_data = rows.each_with_index.map do |record, row_index|
        error!(path, "cycle #{moe_cycle} row #{row_index} is not an object") unless record.is_a?(Hash)
        actual_row = uint(record['row'], 'row index', path, max: VERIFY_ROWS - 1)
        row_position = uint(record['position'], 'row position', path)
        error!(path, "cycle #{moe_cycle} row indices are not ordered") unless actual_row == row_index
        error!(path, "cycle #{moe_cycle} row position is misaligned") unless row_position == position + row_index
        input = uint(record['input_token'], 'input token', path, max: UINT32_MAX)
        feature = uint_array(record['feature_bf16_bits'], 'feature BF16 bits', path,
                             length: selector_rank, max: 0xffff)
        error!(path, "cycle #{moe_cycle} row #{row_index} contains nonfinite BF16 feature") if feature.any? { |bits| (bits & 0x7f80) == 0x7f80 }
        proposal_index = record['proposal_index']
        proposal_token = record['proposal_token']
        if row_index.zero?
          error!(path, 'row zero must not name a proposal') unless proposal_index.nil? && proposal_token.nil?
        else
          expected_index = row_index - 1
          token = uint(proposal_token, 'proposal token', path, max: UINT32_MAX)
          error!(path, "cycle #{moe_cycle} proposal index is misaligned") unless proposal_index == expected_index
          error!(path, "cycle #{moe_cycle} proposal token/input mismatch at row #{row_index}") unless token == proposals[expected_index] && input == token
        end
        { row: row_index, position: row_position, input: input,
          proposal_index: proposal_index, proposal_token: proposal_token,
          feature_bits: feature }
      end
      base = base_identity(request, moe_cycle, position)
      error!(path, "duplicate selector identity #{base.inspect}") if seen_base[base]
      seen_base[base] = true
      { event: event, request: request, moe_cycle: moe_cycle, lane: lane,
        position: position, verify_rows: verify_rows, retained_rows: retained_rows,
        selector_rank: selector_rank, proposals: proposals, rows: row_data, warmup: request >= WARMUP_MIN }
    end.tap do |cycles|
      error!(path, 'selector event numbers are not sequential') unless event_ids == (0...event_ids.length).to_a
    end
  end

  def route_records(path)
    records, = read_bounded_trace(path, 'routes')
    numbers = []
    routes = []
    records.each_with_index do |row, index|
      error!(path, "record #{index}: expected routes") unless row['type'] == 'routes'
      number = uint(row['number'], 'route number', path)
      numbers << number
      phase = row['phase']
      error!(path, "record #{index}: invalid phase") unless %w[decode prefill].include?(phase)
      block = uint(row['block'], 'block', path, max: UINT32_MAX)
      timestamp = uint(row['timestamp_ns'], 'route timestamp', path)
      rows = uint(row['rows'], 'route rows', path, max: 1_000_000, positive: true)
      experts = uint(row['experts'], 'experts', path, max: 1_000_000, positive: true)
      top_k = uint(row['top_k'], 'top_k', path, max: experts, positive: true)
      shared = uint(row['shared_slices'], 'shared slices', path, max: 1_000_000)
      route_width = top_k + shared
      selected = uint_array(row['selected'], 'selected routes', path,
                            length: rows * route_width, max: experts + shared - 1)
      row_contexts = array(row['row_contexts'], 'row contexts', path, length: rows)
      if phase == 'prefill'
        previous = nil
        row_contexts.each_with_index do |tuple, row_index|
          tuple = array(tuple, "row context #{row_index}", path, length: 4)
          context = [request_id(tuple[0], path), uint(tuple[1], 'row cycle', path),
                     uint(tuple[2], 'row lane', path, max: MAXIMUM_BATCH_WIDTH - 1),
                     uint(tuple[3], 'row position', path)]
          if previous
            if context[2] == previous[2]
              error!(path, "prefill route record #{number} row contexts are not contiguous") unless
                context[0] == previous[0] && context[1] == previous[1] && context[3] == previous[3] + 1
            else
              error!(path, "prefill route record #{number} lane order is invalid") unless context[2] > previous[2]
            end
          end
          previous = context
        end
        next
      end
      error!(path, "decode route record #{number} is missing row contexts") if row_contexts.empty?
      verify_rows = uint_array(row['verify_rows'], 'verify rows', path, max: VERIFY_ROWS)
      groups = []
      row_contexts.each_with_index do |tuple, row_index|
        tuple = array(tuple, "row context #{row_index}", path, length: 4)
        context = { request: request_id(tuple[0], path), cycle: uint(tuple[1], 'row cycle', path),
                    lane: uint(tuple[2], 'row lane', path, max: MAXIMUM_BATCH_WIDTH - 1),
                    position: uint(tuple[3], 'row position', path) }
        if row_index.zero? || groups.last[:lane] != context[:lane]
          error!(path, "route record #{number} lane order is not increasing") if groups.any? && context[:lane] <= groups.last[:lane]
          groups << { request: context[:request], cycle: context[:cycle], lane: context[:lane],
                      position: context[:position], row_indices: [] }
        else
          group = groups.last
          error!(path, "route record #{number} row contexts are not contiguous") unless
            context[:request] == group[:request] && context[:cycle] == group[:cycle] &&
            context[:position] == group[:position] + group[:row_indices].length
        end
        groups.last[:row_indices] << row_index
      end
      error!(path, "route record #{number} verify-row count does not match lanes") unless verify_rows.length == groups.length
      groups.each_with_index do |group, lane_index|
        error!(path, "route record #{number} lane does not contain #{VERIFY_ROWS} physical rows") unless group[:row_indices].length == VERIFY_ROWS
        active = verify_rows[lane_index]
        error!(path, "route record #{number} verify rows out of range") unless active.between?(1, VERIFY_ROWS)
        group[:row_indices].each_with_index do |flat_index, row_index|
          next if row_index >= active || group[:request] >= WARMUP_MIN

          identity_key = identity(group[:request], group[:cycle], group[:lane], group[:position] + row_index)
          start = flat_index * route_width
          chosen = selected.slice(start, route_width)
          routed = chosen.first(top_k)
          error!(path, "route record #{number} duplicates a routed expert in row #{row_index}") unless routed.uniq.length == top_k
          error!(path, "route record #{number} routed expert is out of range") unless routed.all? { |expert| expert < experts }
          shared_ids = chosen.drop(top_k)
          expected_shared = (experts...(experts + shared)).to_a
          error!(path, "route record #{number} shared expert IDs mismatch") unless shared_ids == expected_shared
          routes << { identity: identity_key, cycle_position: group[:position],
                      block: block,
                      experts: routed, shared_experts: shared_ids,
                      verify_rows: active,
                      route_timestamp_ns: timestamp }
        end
      end
    end
    error!(path, 'route numbers are not sequential') unless numbers == (0...numbers.length).to_a
    routes
  end

  def join_traces(decode_path, selector_path, routes_path)
    decodes = decode_cycles(decode_path)
    selectors = selector_cycles(selector_path)
    route_rows = route_records(routes_path)
    decode_by_base = {}
    decodes.each do |cycle|
      next if cycle[:warmup]
      key = base_identity(cycle[:request], cycle[:moe_cycle], cycle[:position])
      decode_by_base[key] = cycle
    end
    selector_by_base = {}
    selectors.each do |cycle|
      next if cycle[:warmup]
      key = base_identity(cycle[:request], cycle[:moe_cycle], cycle[:position])
      error!(selector_path, "selector cycle has no matching decode cycle #{key.inspect}") unless decode_by_base.key?(key)
      selector_by_base[key] = cycle
    end
    missing = decode_by_base.keys - selector_by_base.keys
    error!(decode_path, "decode cycles missing selector records: #{missing.first(5).inspect}") unless missing.empty?
    error!(decode_path, 'decode trace has no selector cycles') if selector_by_base.empty?

    route_index = Hash.new { |hash, key| hash[key] = [] }
    route_rows.each do |route|
      key = route[:identity]
      error!(routes_path, "route row has no matching selector cycle #{key.inspect}") unless
        selector_by_base.key?(base_identity(key[0], key[1], route[:cycle_position]))
      cycle = selector_by_base.fetch(base_identity(key[0], key[1], route[:cycle_position]))
      error!(routes_path, "route row lane mismatch for #{key.inspect}") unless cycle[:lane] == key[2]
      error!(routes_path, "route row exceeds scheduled verify rows for #{key.inspect}") unless key[3] - cycle[:position] < cycle[:verify_rows]
      error!(routes_path, "route verify rows mismatch for #{key.inspect}") unless route[:verify_rows] == cycle[:verify_rows]
      route_index[key] << route
    end

    seen_route_block = {}
    joined_cycles = selectors.reject { |cycle| cycle[:warmup] }.map do |selector|
      base = base_identity(selector[:request], selector[:moe_cycle], selector[:position])
      decode = decode_by_base.fetch(base)
      error!(decode_path, "selector/decode verify-row mismatch at #{base.inspect}") unless decode[:verified] == selector[:verify_rows]
      error!(decode_path, "selector/decode retained-row mismatch at #{base.inspect}") unless decode[:retained] == selector[:retained_rows]
      error!(decode_path, "selector/decode proposals mismatch at #{base.inspect}") unless decode[:proposals] == selector[:proposals]
      selector[:rows].each do |row|
        error!(decode_path, "selector/decode input mismatch at #{base.inspect} row #{row[:row]}") unless decode[:inputs][row[:row]] == row[:input]
      end
      output_rows = selector[:rows].map do |row|
        key = identity(selector[:request], selector[:moe_cycle], selector[:lane], row[:position])
        matches = route_index.fetch(key, [])
        error!(routes_path, "missing routed expert record for #{key.inspect}") if matches.empty?
        matches.each do |route|
          duplicate_key = [key, route[:block]]
          error!(routes_path, "duplicate route identity/block #{duplicate_key.inspect}") if seen_route_block[duplicate_key]
          seen_route_block[duplicate_key] = true
        end
        {
          'row' => row[:row], 'position' => row[:position], 'scheduled' => true,
          'retained' => row[:row] < selector[:retained_rows],
          'input_token' => row[:input], 'proposal_index' => row[:proposal_index],
          'proposal_token' => row[:proposal_token], 'feature_bf16_bits' => row[:feature_bits],
          'routes' => matches.sort_by { |route| route[:block] }.map do |route|
            { 'block' => route[:block], 'routed_expert_ids' => route[:experts],
              'shared_expert_ids' => route[:shared_experts],
              'route_trace_timestamp_ns' => route[:route_timestamp_ns] }
          end,
          # These source schemas serialize after commands and have no decision
          # or feature-ready time. Do not turn trace order into causal order.
          'decision_timestamp_ns' => nil, 'feature_ready_timestamp_ns' => nil,
          'causal_readiness' => nil, 'training_eligibility' => nil
        }
      end
      { 'request_id' => selector[:request].to_s, 'decode_cycle' => decode[:cycle],
        'moe_cycle' => selector[:moe_cycle], 'lane' => selector[:lane],
        'position' => selector[:position], 'verify_rows' => selector[:verify_rows],
        'retained_rows' => selector[:retained_rows], 'selector_event' => selector[:event],
        'rows' => output_rows }
    end
    {
      'schema_version' => 1,
      'trace_completeness' => 'all three bounded JSONL traces had valid end records and zero dropped records',
      'route_coverage' => 'observed block records are joined by identity; no architecture block inventory is present to detect a block absent from every route record',
      'causal_timestamps' => 'unknown; trace serialization timestamps do not establish decision or feature-ready time',
      'training_eligibility' => 'unknown',
      'counts' => { 'decode_cycles' => decode_by_base.length, 'selector_cycles' => joined_cycles.length,
                    'joined_rows' => joined_cycles.sum { |cycle| cycle['rows'].length },
                    'route_row_block_records' => route_rows.length },
      'cycles' => joined_cycles
    }
  end

  def run(argv)
    options = {}
    parser = OptionParser.new do |opts|
      opts.banner = 'Usage: iq3_trace_join.rb --decode DECODE.jsonl --selector SELECTOR.jsonl --routes ROUTES.jsonl [--output JOIN.json]'
      opts.on('--decode PATH', 'Complete DecodeTrace JSONL') { |value| options[:decode] = value }
      opts.on('--selector PATH', 'Complete SelectorHiddenTrace JSONL') { |value| options[:selector] = value }
      opts.on('--routes PATH', 'Complete MoeTrace routes JSONL') { |value| options[:routes] = value }
      opts.on('--output PATH', 'Write joined JSON (default: stdout)') { |value| options[:output] = value }
      opts.on('-h', '--help', 'Show help') do
        puts opts
        puts <<~HELP

          Inputs must be complete BoundedTrace JSONL files: DecodeTrace cycles,
          SelectorHiddenTrace cycles, and MoeTrace routes. Output joins only
          identities and recorded values. Feature-ready and decision timestamps
          are null because these schemas do not record them. The route trace's
          serialization timestamp is not a readiness timestamp; training
          eligibility remains unknown.
        HELP
        exit 0
      end
    end
    parser.parse!(argv)
    missing = %i[decode selector routes].reject { |key| options[key] }
    raise "missing required options: #{missing.join(', ')}" unless missing.empty?
    report = join_traces(options[:decode], options[:selector], options[:routes])
    json = JSON.pretty_generate(report) + "\n"
    options[:output] ? File.write(options[:output], json) : $stdout.write(json)
    0
  rescue OptionParser::ParseError, RuntimeError, SystemCallError => error
    warn error.message
    2
  end
end

exit IQ3TraceJoin.run(ARGV) if $PROGRAM_NAME == __FILE__
