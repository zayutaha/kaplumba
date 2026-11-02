#!/usr/bin/env ruby
# frozen_string_literal: true

# Strict acceptance gate for full-context grouped-source replay evidence.
# Input is JSONL schema iq3-group-physical-gate-v1; see SCHEMA below.
# This tool does not infer SSD bandwidth or predict runtime. It verifies that
# held-out replay totals include layout-sized demand, speculation and retries.

require 'json'
require 'optparse'
require 'zlib'

module IQ3GroupPhysicalGate
  module_function

  SCHEMA = 'iq3-group-physical-gate-v1'
  CONTEXTS = [128, 1_024, 4_096, 7_168].freeze
  MODES = %w[greedy sampled].freeze
  L2_PROFILES = [3_400, 3_500, 3_584].freeze
  MODEL_BLOCKS = (0...48).to_a.freeze
  TARGETS = {
    '42' => { physical: 15_240_000_000, useful: 12_700_000_000, min_l2: 3_400 },
    '47' => { physical: 13_620_000_000, useful: 11_350_000_000, min_l2: 3_584 }
  }.freeze

  # JSONL schema:
  # begin: {type, schema, model_sha256, scope:"full_context", split:"held_out",
  #         contexts:[128,1024,4096,7168], complete:true}
  # run: {type, run_id, prompt_id, prompt_tokens, generated_tokens, mode,
  #       held_out:true, trace_complete:true, l2_slots,
  #       l1_reservations:[{block,slots:60}, ...]}
  # demand: {type, run_id, access_id, block, layout, group_id, expert_bytes,
  #         group_experts:[...], requested_experts:[...],
  #         cache_tier:"l1"|"l2"|"miss"}
  # read: {type, run_id, read_id, attempt, category:"demand"|"speculative"|"retry",
  #        result:"success"|"failed", access_id, block, layout, group_id,
  #        expert_bytes, group_experts:[...], requested_experts:[...],
  #        payload_bytes}
  # end: {type, events, runs, demands, reads, dropped:0, truncated:false}
  # payload_bytes must equal expert_bytes * group_experts.length: no padded or
  # guessed slot size is accepted. Each retry is a distinct physical read.

  def fail_input(message)
    raise ArgumentError, message
  end

  def open_input(path)
    if path.end_with?('.gz')
      Zlib::GzipReader.open(path) { |input| yield input }
    else
      File.open(path, 'r') { |input| yield input }
    end
  end

  def parse_jsonl(path)
    records = []
    ended = false
    line_number = 0
    open_input(path) do |input|
      input.each_line do |line|
        line_number += 1
        fail_input("#{path}: content after end record") if ended
        record = begin
          JSON.parse(line)
        rescue JSON::ParserError => error
          fail_input("#{path}:#{line_number}: invalid JSON: #{error.message}")
        end
        fail_input("#{path}:#{line_number}: record must be an object") unless record.is_a?(Hash)
        if line_number == 1
          fail_input("#{path}: first record must be a begin header") unless record['type'] == 'begin'
        elsif record['type'] == 'end'
          ended = true
        elsif !%w[run demand read].include?(record['type'])
          fail_input("#{path}:#{line_number}: unexpected record type #{record['type'].inspect}")
        end
        records << record
      end
    end
    fail_input("#{path}: empty input") if records.empty?
    fail_input("#{path}: missing end footer") unless ended
    records
  rescue Zlib::GzipFile::Error, Zlib::Error => error
    fail_input("#{path}: invalid gzip stream: #{error.message}")
  end

  def positive_integer(value, name)
    fail_input("#{name} must be a positive integer") unless value.is_a?(Integer) && value.positive?
    value
  end

  def nonnegative_integer(value, name)
    fail_input("#{name} must be a non-negative integer") unless value.is_a?(Integer) && value >= 0
    value
  end

  def nonempty_string(value, name)
    fail_input("#{name} must be a non-empty string") unless value.is_a?(String) && !value.empty?
    value
  end

  def integer_array(value, name, allow_empty: false)
    fail_input("#{name} must be an array") unless value.is_a?(Array)
    fail_input("#{name} must not be empty") if !allow_empty && value.empty?
    value.each { |item| nonnegative_integer(item, "#{name}[]") }
    fail_input("#{name} must contain unique values") unless value.uniq.length == value.length
    value
  end

  def validate_header(header)
    fail_input("schema must be #{SCHEMA}") unless header['schema'] == SCHEMA
    fail_input('scope must be full_context; 128-token screens are not acceptance evidence') unless
      header['scope'] == 'full_context'
    fail_input('split must be held_out') unless header['split'] == 'held_out'
    fail_input('header must mark complete=true') unless header['complete'] == true
    fail_input('model_sha256 must be 64 hex characters') unless
      header['model_sha256'].is_a?(String) && header['model_sha256'].match?(/\A[0-9a-f]{64}\z/)
    fail_input("contexts must equal #{CONTEXTS.inspect}") unless header['contexts'] == CONTEXTS
  end

  def validate_l1_reservations(value, run_id)
    fail_input("run #{run_id}: l1_reservations must be a non-empty array") unless
      value.is_a?(Array) && !value.empty?
    reservations = {}
    value.each do |item|
      fail_input("run #{run_id}: reservation must be an object") unless item.is_a?(Hash)
      block = nonnegative_integer(item['block'], "run #{run_id} reservation block")
      slots = positive_integer(item['slots'], "run #{run_id} reservation slots")
      fail_input("run #{run_id}: L1 reservation must be 60 slots per block") unless slots == 60
      fail_input("run #{run_id}: duplicate L1 reservation block #{block}") if reservations.key?(block)
      reservations[block] = slots
    end
    unless reservations.keys.sort == MODEL_BLOCKS
      missing = MODEL_BLOCKS - reservations.keys
      extra = reservations.keys - MODEL_BLOCKS
      fail_input("run #{run_id}: L1 reservations must cover blocks 0..47 exactly (missing=#{missing.inspect}, extra=#{extra.inspect})")
    end
    reservations
  end

  def validate_payload(record, name)
    layout = nonempty_string(record['layout'], "#{name} layout")
    group_id = nonempty_string(record['group_id'], "#{name} group_id")
    expert_bytes = positive_integer(record['expert_bytes'], "#{name} expert_bytes")
    members = integer_array(record['group_experts'], "#{name} group_experts")
    requested = integer_array(record['requested_experts'], "#{name} requested_experts")
    fail_input("#{name}: requested experts must be members of the read group") unless
      (requested - members).empty?
    payload = positive_integer(record['payload_bytes'], "#{name} payload_bytes")
    expected = expert_bytes * members.length
    fail_input("#{name}: payload_bytes #{payload} disagrees with layout-sized payload #{expected}") unless
      payload == expected
    [layout, group_id, expert_bytes, members, requested, payload]
  end

  def validate(path, gate: 'both')
    fail_input('gate must be 42, 47, or both') unless %w[42 47 both].include?(gate)
    records = parse_jsonl(path)
    header = records.first
    footer = records.last
    validate_header(header)
    fail_input('end footer must be the last record') unless footer['type'] == 'end'

    events = records[1...-1]
    fail_input("footer events count mismatch: expected #{events.length}") unless footer['events'] == events.length
    fail_input('footer dropped must be zero') unless footer['dropped'] == 0
    fail_input('trace is marked truncated') unless footer['truncated'] == false

    runs = {}
    demands = Hash.new { |hash, key| hash[key] = [] }
    accesses = {}
    reads_by_id = Hash.new { |hash, key| hash[key] = [] }
    layout_sizes = {}
    group_shapes = {}
    demand_read_accesses = []

    events.each do |record|
      case record['type']
      when 'run'
        run_id = nonempty_string(record['run_id'], 'run_id')
        fail_input("duplicate run_id #{run_id}") if runs.key?(run_id)
        prompt_id = nonempty_string(record['prompt_id'], "run #{run_id} prompt_id")
        prompt_tokens = positive_integer(record['prompt_tokens'], "run #{run_id} prompt_tokens")
        fail_input("run #{run_id}: prompt context is not in the required matrix") unless CONTEXTS.include?(prompt_tokens)
        generated_tokens = positive_integer(record['generated_tokens'], "run #{run_id} generated_tokens")
        fail_input("run #{run_id}: short run; at least 1,024 generated tokens required") if generated_tokens < 1_024
        fail_input("run #{run_id}: prompt plus generation exceeds the 8,192-token context limit") if
          prompt_tokens + generated_tokens > 8_192
        mode = record['mode']
        fail_input("run #{run_id}: mode must be greedy or sampled") unless MODES.include?(mode)
        fail_input("run #{run_id}: prompt must be held out") unless record['held_out'] == true
        fail_input("run #{run_id}: trace_complete must be true") unless record['trace_complete'] == true
        l2_slots = positive_integer(record['l2_slots'], "run #{run_id} l2_slots")
        fail_input("run #{run_id}: l2_slots must be one of #{L2_PROFILES.join(', ')}") unless
          L2_PROFILES.include?(l2_slots)
        reservations = validate_l1_reservations(record['l1_reservations'], run_id)
        runs[run_id] = {
          run_id: run_id, prompt_id: prompt_id, prompt_tokens: prompt_tokens,
          generated_tokens: generated_tokens, mode: mode, l2_slots: l2_slots,
          reservations: reservations, demand_count: 0, useful_demand_bytes: 0,
          l1_hits: 0, grouped_l2_hits: 0, source_misses: 0,
          demand_physical_bytes: 0, speculative_physical_bytes: 0,
          retry_physical_bytes: 0, read_attempts: 0
        }
      when 'demand'
        run_id = nonempty_string(record['run_id'], 'demand run_id')
        run = runs[run_id]
        fail_input("demand references unknown run #{run_id}") unless run
        access_id = nonempty_string(record['access_id'], "demand #{run_id} access_id")
        access_key = [run_id, access_id]
        fail_input("duplicate access_id #{access_id} in run #{run_id}") if accesses.key?(access_key)
        block = nonnegative_integer(record['block'], "demand #{access_id} block")
        fail_input("demand #{access_id}: block lacks an L1 reservation") unless run[:reservations].key?(block)
        layout, group_id, expert_bytes, members, requested, = validate_payload_without_read(record, "demand #{access_id}")
        tier = record['cache_tier']
        fail_input("demand #{access_id}: cache_tier must be l1, l2, or miss") unless %w[l1 l2 miss].include?(tier)
        size_key = [run_id, layout]
        if layout_sizes.key?(size_key) && layout_sizes[size_key] != expert_bytes
          fail_input("run #{run_id}: layout #{layout} changes expert_bytes")
        end
        layout_sizes[size_key] = expert_bytes
        shape_key = [run_id, block, layout, group_id]
        shape = [expert_bytes, members]
        if group_shapes.key?(shape_key) && group_shapes[shape_key] != shape
          fail_input("run #{run_id}: group #{group_id} changes layout payload")
        end
        group_shapes[shape_key] = shape
        useful = expert_bytes * requested.length
        demand = {
          run_id: run_id, access_id: access_id, block: block, layout: layout,
          group_id: group_id, expert_bytes: expert_bytes, group_experts: members,
          requested_experts: requested, cache_tier: tier, useful_bytes: useful
        }
        accesses[access_key] = demand
        demands[run_id] << demand
        run[:demand_count] += 1
        run[:useful_demand_bytes] += useful
        run[:l1_hits] += 1 if tier == 'l1'
        run[:grouped_l2_hits] += 1 if tier == 'l2'
        run[:source_misses] += 1 if tier == 'miss'
      when 'read'
        run_id = nonempty_string(record['run_id'], 'read run_id')
        run = runs[run_id]
        fail_input("read references unknown run #{run_id}") unless run
        read_id = nonempty_string(record['read_id'], "read #{run_id} read_id")
        attempt = positive_integer(record['attempt'], "read #{read_id} attempt")
        category = record['category']
        fail_input("read #{read_id}: category must be demand, speculative, or retry") unless
          %w[demand speculative retry].include?(category)
        result = record['result']
        fail_input("read #{read_id}: result must be success or failed") unless %w[success failed].include?(result)
        block = nonnegative_integer(record['block'], "read #{read_id} block")
        fail_input("read #{read_id}: block lacks an L1 reservation") unless run[:reservations].key?(block)
        layout, group_id, expert_bytes, members, requested, payload =
          validate_payload(record, "read #{read_id}")
        size_key = [run_id, layout]
        if layout_sizes.key?(size_key) && layout_sizes[size_key] != expert_bytes
          fail_input("run #{run_id}: layout #{layout} changes expert_bytes")
        end
        layout_sizes[size_key] = expert_bytes
        shape_key = [run_id, block, layout, group_id]
        shape = [expert_bytes, members]
        if group_shapes.key?(shape_key) && group_shapes[shape_key] != shape
          fail_input("run #{run_id}: read group #{group_id} differs from its layout-sized demand group")
        end
        group_shapes[shape_key] = shape
        access_id = record['access_id']
        if category == 'demand'
          fail_input("demand read #{read_id}: attempt must be 1") unless attempt == 1
          access_id = nonempty_string(access_id, "demand read #{read_id} access_id")
          access = accesses[[run_id, access_id]]
          fail_input("demand read #{read_id}: no matching demand miss") unless access && access[:cache_tier] == 'miss'
          fail_input("demand read #{read_id}: group differs from demand") unless
            [access[:block], access[:layout], access[:group_id], access[:expert_bytes],
             access[:group_experts], access[:requested_experts]] ==
            [block, layout, group_id, expert_bytes, members, requested]
          demand_read_accesses << [run_id, access_id]
        elsif category == 'speculative'
          fail_input("speculative read #{read_id}: attempt must be 1") unless attempt == 1
          fail_input("speculative read #{read_id}: access_id must be absent") unless access_id.nil?
        else
          fail_input("retry read #{read_id}: attempt must be greater than 1") unless attempt > 1
          nonempty_string(access_id, "retry read #{read_id} access_id") unless access_id.nil?
        end
        read_key = [run_id, read_id]
        previous = reads_by_id[read_key]
        expected_attempt = previous.length + 1
        fail_input("read #{read_id}: attempt sequence must be #{expected_attempt}") unless attempt == expected_attempt
        if previous.empty?
          fail_input("read #{read_id}: first attempt must be demand or speculative") if category == 'retry'
        else
          fail_input("read #{read_id}: later attempts must be retry records") unless category == 'retry'
          first = previous.first
          fail_input("read #{read_id}: retry changes read payload") unless
            [first[:block], first[:layout], first[:group_id], first[:expert_bytes],
             first[:group_experts], first[:requested_experts], first[:access_id]] ==
            [block, layout, group_id, expert_bytes, members, requested, access_id]
          fail_input("read #{read_id}: retry follows a successful attempt") if previous.any? { |item| item[:result] == 'success' }
        end
        read = {
          run_id: run_id, read_id: read_id, attempt: attempt, category: category,
          result: result, block: block, layout: layout, group_id: group_id,
          expert_bytes: expert_bytes, group_experts: members,
          requested_experts: requested, payload_bytes: payload, access_id: access_id
        }
        previous << read
        run[:read_attempts] += 1
        case category
        when 'demand' then run[:demand_physical_bytes] += payload
        when 'speculative' then run[:speculative_physical_bytes] += payload
        when 'retry' then run[:retry_physical_bytes] += payload
        end
      end
    end

    fail_input('held-out evidence must contain at least three distinct prompt IDs') unless
      runs.values.map { |run| run[:prompt_id] }.uniq.length >= 3

    demand_misses = accesses.each_with_object([]) do |((run_id, access_id), item), list|
      list << [run_id, access_id] if item[:cache_tier] == 'miss'
    end.sort
    fail_input('every source-miss demand must have exactly one initial demand read') unless
      demand_read_accesses.sort == demand_misses

    reads_by_id.each do |(run_id, read_id), attempts|
      fail_input("read #{read_id}: payload signature changes between attempts") unless attempts.map do |item|
        [item[:block], item[:layout], item[:group_id], item[:expert_bytes],
         item[:group_experts], item[:requested_experts], item[:access_id]]
      end.uniq.length == 1
      first = attempts.first
      fail_input("read #{read_id}: attempts must end in success") if
        first[:category] == 'demand' && attempts.none? { |item| item[:result] == 'success' }
      fail_input("read #{read_id}: speculative retry result is inconsistent") if
        first[:category] == 'speculative' && attempts.any? { |item| item[:category] == 'demand' }
    end

    footer_counts = {
      'runs' => runs.length,
      'demands' => demands.values.sum(&:length),
      'reads' => reads_by_id.values.sum(&:length)
    }
    footer_counts.each do |key, count|
      fail_input("footer #{key} count mismatch") unless footer[key] == count
    end

    # Every profile is checked independently; no profile can borrow another
    # profile's missing context/mode cell or favorable bytes.
    profiles = runs.values.map { |run| run[:l2_slots] }.uniq.sort
    profile_results = {}
    profiles.each do |l2_slots|
      profile_runs = runs.values.select { |run| run[:l2_slots] == l2_slots }
      per_run = profile_runs.map do |run|
        physical = run[:demand_physical_bytes] + run[:speculative_physical_bytes] + run[:retry_physical_bytes]
        useful = run[:useful_demand_bytes]
        factor = 128.0 / run[:generated_tokens]
        {
          run_id: run[:run_id], prompt_id: run[:prompt_id],
          prompt_tokens: run[:prompt_tokens], generated_tokens: run[:generated_tokens],
          mode: run[:mode], l1_reservations: run[:reservations].sort.to_h,
          grouped_l1_hits: run[:l1_hits], grouped_l2_hits: run[:grouped_l2_hits],
          source_misses: run[:source_misses], demand_events: run[:demand_count],
          demand_physical_bytes_per_128: physical_round(run[:demand_physical_bytes] * factor),
          speculative_physical_bytes_per_128: physical_round(run[:speculative_physical_bytes] * factor),
          retry_physical_bytes_per_128: physical_round(run[:retry_physical_bytes] * factor),
          total_physical_bytes_per_128: physical_round(physical * factor),
          useful_demand_bytes_per_128: physical_round(useful * factor),
          amplification: useful.zero? ? nil : (physical.to_f / useful).round(4)
        }
      end
      target_results = {}
      TARGETS.each do |target, limits|
        eligible = l2_slots >= limits[:min_l2] &&
                   profile_runs.all? { |run| run[:reservations].values.all? { |slots| slots == 60 } }
        cells = profile_runs.map { |run| [run[:prompt_tokens], run[:mode]] }.uniq
        expected_cells = CONTEXTS.product(MODES)
        missing = expected_cells - cells
        eligible &&= missing.empty?
        checked_runs = per_run.map do |item|
          physical_limit = limits[:physical]
          useful_limit = limits[:useful]
          amp = item[:amplification]
          item.merge(
            physical_pass: item[:total_physical_bytes_per_128] <= physical_limit,
            useful_pass: item[:useful_demand_bytes_per_128] <= useful_limit,
            amplification_pass: !amp.nil? && amp <= 1.2
          )
        end
        failures = checked_runs.reject do |item|
          item[:physical_pass] && item[:useful_pass] && item[:amplification_pass]
        end
        target_results[target] = {
          eligible: eligible, passed: eligible && failures.empty?,
          missing_context_modes: missing.map { |context, mode| { prompt_tokens: context, mode: mode } },
          limits: { physical_bytes_per_128: limits[:physical], useful_demand_bytes_per_128: limits[:useful],
                    max_amplification: 1.2 },
          failing_runs: failures.map { |item| item[:run_id] }
        }
      end
      profile_results[l2_slots.to_s] = { runs: per_run, gates: target_results }
    end

    gate_names = gate == 'both' ? %w[42 47] : [gate]
    overall = {}
    gate_names.each do |target|
      passed_profiles = profile_results.each_with_object([]) do |(slots, result), list|
        list << slots.to_i if result[:gates][target][:passed]
      end
      overall[target] = { passed: !passed_profiles.empty?, passing_l2_profiles: passed_profiles }
    end

    {
      schema: SCHEMA, model_sha256: header['model_sha256'],
      contexts: CONTEXTS, modes: MODES, profiles: profile_results,
      gates: overall, accepted: overall.values.all? { |result| result[:passed] }
    }
  end

  def validate_payload_without_read(record, name)
    layout = nonempty_string(record['layout'], "#{name} layout")
    group_id = nonempty_string(record['group_id'], "#{name} group_id")
    expert_bytes = positive_integer(record['expert_bytes'], "#{name} expert_bytes")
    members = integer_array(record['group_experts'], "#{name} group_experts")
    requested = integer_array(record['requested_experts'], "#{name} requested_experts")
    fail_input("#{name}: requested experts must be members of the group") unless (requested - members).empty?
    [layout, group_id, expert_bytes, members, requested]
  end

  def physical_round(value)
    value.round
  end

  def cli(argv)
    options = { gate: 'both' }
    parser = OptionParser.new do |opts|
      opts.banner = 'Usage: iq3_group_physical_gate.rb [--gate 42|47|both] EVIDENCE.jsonl[.gz]'
      opts.on('--gate NAME', %w[42 47 both], 'Gate to require (default: both)') { |name| options[:gate] = name }
      opts.on('-h', '--help', 'Show help') do
        puts opts
        return 0
      end
    end
    parser.parse!(argv)
    fail_input('one evidence JSONL path is required') unless argv.length == 1
    result = validate(argv.first, gate: options[:gate])
    puts JSON.pretty_generate(result)
    result[:accepted] ? 0 : 1
  rescue ArgumentError => error
    warn "iq3_group_physical_gate: #{error.message}"
    2
  end
end

exit(IQ3GroupPhysicalGate.cli(ARGV)) if $PROGRAM_NAME == __FILE__
