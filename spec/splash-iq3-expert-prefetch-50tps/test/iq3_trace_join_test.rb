# frozen_string_literal: true

require 'minitest/autorun'
require 'json'
require 'tmpdir'
require 'fileutils'
require_relative '../tools/iq3_trace_join'

class IQ3TraceJoinTest < Minitest::Test
  VERIFY_ROWS = 8
  PROPOSAL_TOKENS = 7
  SELECTOR_RANK = 256

  def with_fixture
    Dir.mktmpdir('iq3-trace-join') { |dir| yield dir }
  end

  def write_trace(path, rows, counter)
    records = [{ type: 'begin', version: 1, pid: 123, limit_bytes: 100_000 }] + rows
    records << { type: 'end', counter => rows.length, dropped: 0, truncated: false }
    File.write(path, records.map(&:to_json).join("\n") + "\n")
  end

  def selector_row(index, input, proposals)
    {
      row: index, position: 100 + index, input_token: input,
      proposal_index: index.zero? ? nil : index - 1,
      proposal_token: index.zero? ? nil : proposals[index - 1],
      feature_bf16_bits: Array.new(SELECTOR_RANK, 0)
    }
  end

  def route_record(number, block)
    experts = 4
    top_k = 2
    shared = 1
    selected = Array.new(VERIFY_ROWS) { [1, 3, experts] }.flatten
    {
      type: 'routes', number: number, block: block, timestamp_ns: 9000 + number,
      phase: 'decode', rows: VERIFY_ROWS, tile_rows: 8, experts: experts, top_k: top_k,
      shared_slices: shared,
      row_contexts: (0...VERIFY_ROWS).map { |row| [17, 0, 0, 100 + row] },
      verify_rows: [3], selected: selected
    }
  end

  def fixture(dir)
    decode = File.join(dir, 'decode.jsonl')
    selector = File.join(dir, 'selector.jsonl')
    routes = File.join(dir, 'routes.jsonl')
    proposals = [11, 12, 13, 14, 15, 16, 17]
    inputs = [99, 11, 12, 777, 778, 779, 780, 781]
    decode_rows = [{
      type: 'cycle', request: '17', cycle: 0, moe_cycle: 0, position: 100,
      verified: 3, retained: 2, accepted: 1, input: inputs, proposals: proposals,
      output: [99, 11]
    }]
    selector_rows = [{
      type: 'selector_hidden', event: 0, request: 17, moe_cycle: 0, lane: 0,
      position: 100, verify_rows: 3, retained_rows: 2, selector_rank: SELECTOR_RANK,
      proposals: proposals,
      rows: [selector_row(0, 99, proposals), selector_row(1, 11, proposals), selector_row(2, 12, proposals)]
    }]
    route_rows = [
      { type: 'routes', number: 0, phase: 'prefill', block: 0, timestamp_ns: 8999,
        rows: 2, experts: 4, top_k: 2,
        shared_slices: 1, selected: [0, 1, 4, 0, 1, 4],
        row_contexts: [[17, 0, 0, 0], [17, 0, 0, 1]] },
      route_record(1, 3), route_record(2, 9)
    ]
    write_trace(decode, decode_rows, :cycles)
    write_trace(selector, selector_rows, :cycles)
    write_trace(routes, route_rows, :routes)
    { decode: decode, selector: selector, routes: routes,
      decode_rows: decode_rows, selector_rows: selector_rows, route_rows: route_rows }
  end

  def write_fixture(fixture)
    write_trace(fixture[:decode], fixture[:decode_rows], :cycles)
    write_trace(fixture[:selector], fixture[:selector_rows], :cycles)
    write_trace(fixture[:routes], fixture[:route_rows], :routes)
  end

  def add_second_lane(fixture)
    proposals = [21, 22, 23, 24, 25, 26, 27]
    fixture[:decode_rows] << {
      type: 'cycle', request: '18', cycle: 0, moe_cycle: 0, position: 200,
      verified: 2, retained: 1, accepted: 0,
      input: [55, 21, 777, 778, 779, 780, 781, 782], proposals: proposals,
      output: [55]
    }
    fixture[:selector_rows] << {
      type: 'selector_hidden', event: 1, request: 18, moe_cycle: 0, lane: 1,
      position: 200, verify_rows: 2, retained_rows: 1, selector_rank: SELECTOR_RANK,
      proposals: proposals,
      rows: [selector_row(0, 55, proposals).merge(position: 200),
             selector_row(1, 21, proposals).merge(position: 201)]
    }
    fixture[:route_rows].drop(1).each do |record|
      record[:rows] = 16
      record[:verify_rows] = [3, 2]
      record[:selected] = Array.new(16) { [1, 3, 4] }.flatten
      record[:row_contexts] = (0...8).map { |row| [17, 0, 0, 100 + row] } +
                              (0...8).map { |row| [18, 0, 1, 200 + row] }
    end
    fixture
  end

  def joined(fixture)
    IQ3TraceJoin.join_traces(fixture[:decode], fixture[:selector], fixture[:routes])
  end

  def test_joins_actual_schemas_by_request_cycle_lane_and_position
    with_fixture do |dir|
      input = fixture(dir)
      result = joined(input)
      assert_equal 1, result['counts']['decode_cycles']
      assert_equal 1, result['counts']['selector_cycles']
      assert_equal 3, result['counts']['joined_rows']
      cycle = result['cycles'].first
      assert_equal ['17', 0, 0, 100], cycle.values_at('request_id', 'moe_cycle', 'lane', 'position')
      assert_equal [true, true, false], cycle['rows'].map { |row| row['retained'] }
      assert_equal [11, 11], cycle['rows'][1].values_at('proposal_token', 'input_token')
      assert_equal [3, 9], cycle['rows'][0]['routes'].map { |route| route['block'] }
      assert_equal [1, 3], cycle['rows'][0]['routes'][0]['routed_expert_ids']
      assert_equal [4], cycle['rows'][0]['routes'][0]['shared_expert_ids']
      assert_equal 9001, cycle['rows'][0]['routes'][0]['route_trace_timestamp_ns']
      cycle['rows'].each do |row|
        assert_nil row['decision_timestamp_ns']
        assert_nil row['feature_ready_timestamp_ns']
        assert_nil row['causal_readiness']
        assert_nil row['training_eligibility']
      end
      assert_equal 'unknown', result['training_eligibility']
    end
  end

  def test_joins_batched_lanes_without_crossing_request_rows
    with_fixture do |dir|
      input = add_second_lane(fixture(dir))
      write_fixture(input)
      result = joined(input)
      assert_equal 2, result['counts']['decode_cycles']
      assert_equal [['17', 0, 100], ['18', 1, 200]],
                   result['cycles'].map { |cycle| cycle.values_at('request_id', 'lane', 'position') }
      assert_equal [3, 2], result['cycles'].map { |cycle| cycle['verify_rows'] }
      assert_equal [2, 1], result['cycles'].map { |cycle| cycle['retained_rows'] }
      assert_equal 2, result['cycles'][1]['rows'].length
      assert_equal [21, 21], result['cycles'][1]['rows'][1].values_at('proposal_token', 'input_token')
      assert_equal [3, 9], result['cycles'][1]['rows'][0]['routes'].map { |route| route['block'] }
    end
  end

  def test_incomplete_truncated_dropped_and_malformed_traces_fail_closed
    with_fixture do |dir|
      input = fixture(dir)
      File.write(input[:routes], "{not-json}\n")
      assert_match(/malformed JSON/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      File.write(input[:selector], File.readlines(input[:selector]).first(2).join)
      assert_match(/missing end record/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      File.write(input[:decode], File.read(input[:decode]).delete_suffix("\n"))
      assert_match(/incomplete JSONL/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:route_rows].insert(-1, { type: 'truncated', written_routes: 1 })
      write_fixture(input)
      assert_match(/truncated trace/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      write_trace(input[:decode], input[:decode_rows], :cycles)
      records = File.readlines(input[:decode], chomp: true).map { |line| JSON.parse(line) }
      records.last['cycles'] += 1
      File.write(input[:decode], records.map(&:to_json).join("\n") + "\n")
      assert_match(/invalid cycles count/, assert_raises(RuntimeError) { joined(input) }.message)

      write_trace(input[:decode], input[:decode_rows], :cycles)
      records = File.readlines(input[:decode], chomp: true).map { |line| JSON.parse(line) }
      records.last['dropped'] = 1
      File.write(input[:decode], records.map(&:to_json).join("\n") + "\n")
      assert_match(/dropped records/, assert_raises(RuntimeError) { joined(input) }.message)
    end
  end

  def test_missing_or_duplicate_cycle_and_route_identities_fail
    with_fixture do |dir|
      input = fixture(dir)
      input[:selector_rows].clear
      write_fixture(input)
      assert_match(/missing selector records/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:selector_rows] << input[:selector_rows].first.merge(event: 1)
      write_fixture(input)
      assert_match(/duplicate selector identity/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      extra = input[:selector_rows].first.dup
      extra[:event] = 1
      extra[:position] = 200
      extra[:rows] = extra[:rows].map.with_index { |row, index| row.merge(position: 200 + index) }
      input[:selector_rows] << extra
      write_fixture(input)
      assert_match(/no matching decode cycle/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:decode_rows] << input[:decode_rows].first
      write_fixture(input)
      assert_match(/duplicate decode identity/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:route_rows] << input[:route_rows][1].merge(number: 3)
      write_fixture(input)
      assert_match(/duplicate route identity\/block/, assert_raises(RuntimeError) { joined(input) }.message)
    end
  end

  def test_input_proposal_row_count_and_retained_alignment_fail
    with_fixture do |dir|
      input = fixture(dir)
      input[:decode_rows][0][:input][1] = 999
      write_fixture(input)
      assert_match(/input\/proposal mismatch/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:selector_rows][0][:rows][2][:input_token] = 999
      write_fixture(input)
      assert_match(/proposal token\/input mismatch/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:selector_rows][0][:retained_rows] = 1
      write_fixture(input)
      assert_match(/retained-row mismatch/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:route_rows][1][:verify_rows] = [2]
      write_fixture(input)
      assert_match(/verify rows mismatch/, assert_raises(RuntimeError) { joined(input) }.message)
    end
  end

  def test_route_position_lane_shape_and_expert_corruption_fail
    with_fixture do |dir|
      input = fixture(dir)
      input[:route_rows][1][:row_contexts][1][3] += 1
      write_fixture(input)
      assert_match(/not contiguous/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:route_rows][1][:row_contexts].each { |context| context[2] = 1 }
      write_fixture(input)
      assert_match(/selector cycle|lane mismatch/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:route_rows][1][:selected][0] = 99
      write_fixture(input)
      assert_match(/selected routes/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:route_rows][1][:selected][0] = input[:route_rows][1][:selected][1]
      write_fixture(input)
      assert_match(/duplicates a routed expert/, assert_raises(RuntimeError) { joined(input) }.message)

      input = fixture(dir)
      input[:selector_rows][0][:rows][1][:feature_bf16_bits][0] = 0x7f80
      write_fixture(input)
      assert_match(/nonfinite BF16/, assert_raises(RuntimeError) { joined(input) }.message)
    end
  end

  def test_missing_route_and_wrong_identity_sabotage_are_detected
    with_fixture do |dir|
      input = fixture(dir)
      input[:route_rows] = input[:route_rows].first(1)
      write_fixture(input)
      assert_match(/missing routed expert record/, assert_raises(RuntimeError) { joined(input) }.message)

      # Fail-first intervention on the join key's position field. If the join
      # path stops checking position, this real schema corruption can be
      # silently attached to the wrong cycle.
      input = fixture(dir)
      input[:route_rows][1][:row_contexts][0][3] = 101
      write_fixture(input)
      error = assert_raises(RuntimeError) { joined(input) }
      assert_match(/contiguous|matching selector cycle/, error.message)
    end
  end
end
