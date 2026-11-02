# frozen_string_literal: true

require 'json'
require 'fileutils'
require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'tmpdir'
require_relative '../tools/iq3_acceptance_matrix'

class IQ3AcceptanceMatrixTest < Minitest::Test
  TOOL = File.expand_path('../tools/iq3_acceptance_matrix.rb', __dir__)
  PROFILE = '60/3,584'

  def make_manifest(directory, rate_ms: 2_650, profile: PROFILE, device_rate: 5.05,
                    predictor_kind: 'real_t4', recall: nil, precision: nil,
                    physical_bytes: nil, predictor_rate: nil, mutate: nil)
    FileUtils.mkdir_p(directory)
    cells = IQ3AcceptanceMatrix::REQUIRED_CELLS
    runs = []
    cells.each do |cell, identity|
      1.upto(3) do |repeat|
        stem = "#{cell}-#{repeat}"
        status_path = File.join(directory, "#{stem}-status.jsonl")
        window_path = File.join(directory, "#{stem}-windows.json")
        rows = status_rows(rate_ms: rate_ms, request_id: runs.length + 1)
        File.open(status_path, 'wb') { |file| rows.each { |row| file.puts(JSON.generate(row)) } }
        report = IQ3StatusWindowAudit.audit(status_path)
        File.write(window_path, JSON.generate(report))
        runs << {
          'cell' => cell,
          'repeat' => repeat,
          'prompt_tokens' => identity.fetch(:prompt_tokens),
          'generation_tokens' => 1_024,
          'mode' => identity.fetch(:mode),
          'status_snapshots' => File.basename(status_path),
          'window_report' => File.basename(window_path),
          'exactness' => {
            'source' => identity.fetch(:mode) == 'greedy' ? 'same_int8_reference' : 'sampled_distribution_gate',
            'passed' => true,
            'receipt' => receipt(directory, "#{stem}-exactness.txt")
          },
          'footprint' => {
            'source' => 'time_l',
            'peak_phys_footprint_bytes' => 18_700_000_000,
            'receipt' => receipt(directory, "#{stem}-footprint.txt")
          },
          'swap' => {
            'source' => 'vm.swapusage',
            'before_bytes' => 100,
            'after_bytes' => 100,
            'receipt' => receipt(directory, "#{stem}-swap.txt")
          },
          'process' => {
            'count' => 1,
            'pids' => [90_000 + runs.length],
            'receipt' => receipt(directory, "#{stem}-process.txt")
          },
          'compute_envelope_tps' => 49.0
        }
      end
    end
    predictor = {
      'kind' => predictor_kind,
      'receipt' => receipt(directory, 'predictor.txt'),
      'demand_bytes' => predictor_kind == 'real_80_70' ? 12_944_000_000 : 13_325_000_000
    }
    predictor['recall'] = recall unless recall.nil?
    predictor['precision'] = precision unless precision.nil?
    predictor['physical_bytes'] = physical_bytes unless physical_bytes.nil?
    predictor['rate_gbps'] = predictor_rate unless predictor_rate.nil?
    manifest = {
      'schema_version' => 1,
      'device' => {
        'profile' => profile, 'rate_gbps' => device_rate, 'source' => 'measured_extent',
        'receipt' => receipt(directory, 'device.txt')
      },
      'memory' => {
        'source' => 'measured_phase_plan', 'phase_plan_pass' => true,
        'receipt' => receipt(directory, 'memory.txt')
      },
      'predictor' => predictor,
      'runs' => runs
    }
    mutate&.call(manifest, directory)
    path = File.join(directory, 'manifest.json')
    File.write(path, JSON.pretty_generate(manifest))
    path
  end

  def status_rows(rate_ms:, request_id:)
    rows = [{
      'request_id' => request_id, 'source' => 'native_status',
      'decode_output_tokens' => 0, 'decode_wall_ms' => 0.0
    }]
    1.upto(8) do |index|
      rows << {
        'request_id' => request_id, 'source' => 'native_status',
        'decode_output_tokens' => index * 128,
        'decode_wall_ms' => index * rate_ms.to_f
      }
    end
    rows.last['complete'] = true
    rows
  end

  def receipt(directory, name)
    path = File.join(directory, name)
    File.write(path, "measured receipt fixture: #{name}\n")
    File.basename(path)
  end

  def with_manifest(**options)
    Dir.mktmpdir('iq3-acceptance-matrix') do |directory|
      yield make_manifest(directory, **options), directory
    end
  end

  def audit(path)
    IQ3AcceptanceMatrix.audit(path)
  end

  def assert_invalid(path, fragment)
    error = assert_raises(IQ3AcceptanceMatrix::InvalidManifest) { audit(path) }
    assert_includes error.message, fragment
  end

  def test_accepts_measured_native_status_matrix_and_reports_floor_and_47
    with_manifest do |path, _directory|
      report = audit(path)
      assert_equal 24, report.fetch(:observed_runs)
      assert report.fetch(:floor_42_pass)
      assert report.fetch(:target_47_pass)
      assert_operator report.fetch(:eight_cell_median_tok_per_second), :>=, 47.0
      assert report.fetch(:target_47_primary_cells_pass)
      assert_equal %w[C2 C2s C3 C3s], report.fetch(:target_47_eligible_long_cells)
    end
  end

  def test_accepts_the_exact_42_cell_median_boundary
    with_manifest(rate_ms: 128_000.0 / 42.0, profile: '60/3,500', device_rate: 4.85) do |path, _directory|
      report = audit(path)
      assert report.fetch(:floor_42_pass)
      report.fetch(:cells).each_value do |cell|
        assert_in_delta 42.0, cell.fetch(:median_tok_per_second), 1e-10
      end
    end
  end

  def test_accepts_42_but_reports_47_failed_when_rate_is_below_target
    with_manifest(rate_ms: 2_850) do |path, _directory|
      report = audit(path)
      assert report.fetch(:floor_42_pass)
      refute report.fetch(:target_47_pass)
      refute report.fetch(:target_47_primary_cells_pass)
    end
  end

  def test_accepts_real_80_70_path_at_its_device_and_prediction_boundaries
    with_manifest(predictor_kind: 'real_80_70', recall: 0.80, precision: 0.70,
                  device_rate: 4.90, physical_bytes: nil) do |path, _directory|
      manifest = JSON.parse(File.read(path))
      manifest['predictor']['demand_bytes'] = 13_620_000_000
      File.write(path, JSON.pretty_generate(manifest))
      report = audit(path)
      assert report.fetch(:predictor_47_gate_pass)
      assert report.fetch(:target_47_pass)
    end
  end

  def test_accepts_46_tok_per_second_as_the_47_path_per_run_minimum
    with_manifest(mutate: lambda { |manifest, directory|
      row = manifest.fetch('runs').find { |item| item['cell'] == 'C0' && item['repeat'] == 1 }
      status_path = File.join(directory, row['status_snapshots'])
      rows = status_rows(rate_ms: 128_000.0 / 46.0, request_id: 61)
      File.write(status_path, rows.map { |item| JSON.generate(item) }.join("\n") + "\n")
      report = IQ3StatusWindowAudit.audit(status_path)
      File.write(File.join(directory, row['window_report']), JSON.generate(report))
    }) do |path, _directory|
      report = audit(path)
      assert_operator report.dig(:cells, 'C0', :run_rates).first, :>=, 46.0
      assert report.fetch(:target_47_primary_cells_pass)
    end
  end

  def test_42_device_ladder_is_required_even_when_measured_run_rate_is_fast
    with_manifest(profile: '60/3,500', device_rate: 4.84) do |path, _directory|
      report = audit(path)
      refute report.fetch(:device_42_gate_pass)
      refute report.fetch(:floor_42_pass)
    end
  end

  def test_rejects_per_run_floor_failure_even_when_cell_median_would_pass
    with_manifest(mutate: lambda { |manifest, _directory|
      row = manifest.fetch('runs').find { |run| run['cell'] == 'C0' && run['repeat'] == 1 }
      row['status_snapshots'] = 'slow.jsonl'
      # A stable native receipt at 41.49 tok/s; the other two C0 runs remain fast.
      rows = status_rows(rate_ms: 3_085, request_id: 99)
      File.write(File.join(_directory, 'slow.jsonl'), rows.map { |item| JSON.generate(item) }.join("\n") + "\n")
      report = IQ3StatusWindowAudit.audit(File.join(_directory, 'slow.jsonl'))
      File.write(File.join(_directory, 'slow-window.json'), JSON.generate(report))
      row['window_report'] = 'slow-window.json'
    }) do |path, _directory|
      report = audit(path)
      refute report.fetch(:floor_42_pass)
      assert_operator report.dig(:cells, 'C0', :median_tok_per_second), :>, 42.0
    end
  end

  def test_rejects_cell_median_below_42_even_when_each_run_clears_41_5
    with_manifest(rate_ms: 3_075, profile: '60/3,500', device_rate: 4.85) do |path, _directory|
      report = audit(path)
      assert report.fetch(:cells).values.all? { |cell| cell[:run_rates].all? { |rate| rate >= 41.5 } }
      assert report.fetch(:cells).values.all? { |cell| cell[:median_tok_per_second] < 42.0 }
      refute report.fetch(:floor_42_pass)
    end
  end

  def test_rejects_unstable_windows_even_when_full_run_rate_is_fast
    with_manifest(mutate: lambda { |manifest, directory|
      row = manifest.fetch('runs').first
      status_path = File.join(directory, row['status_snapshots'])
      rows = status_rows(rate_ms: 2_550, request_id: 812)
      # Put one long interval in the middle; the full-run rate remains above
      # the floor, while a pair-window around this stall falls below 90%.
      rows[4]['decode_wall_ms'] = rows[3]['decode_wall_ms'] + 5_000.0
      rows[5..].each { |entry| entry['decode_wall_ms'] += 2_450.0 }
      File.write(status_path, rows.map { |item| JSON.generate(item) }.join("\n") + "\n")
      window = IQ3StatusWindowAudit.audit(status_path)
      File.write(File.join(directory, row['window_report']), JSON.generate(window))
    }) do |path, _directory|
      report = audit(path)
      assert_operator report.dig(:cells, 'C0', :run_rates).first, :>, 41.5
      refute report.dig(:cells, 'C0', :rolling_windows_stable)
      refute report.fetch(:floor_42_pass)
    end
  end

  def test_rejects_missing_and_duplicate_cells
    with_manifest(mutate: ->(manifest, _) { manifest['runs'].pop }) do |path, _directory|
      assert_invalid(path, 'exactly 24')
    end
    with_manifest(mutate: lambda { |manifest, _|
      manifest['runs'][-1]['cell'] = manifest['runs'][0]['cell']
      manifest['runs'][-1]['repeat'] = manifest['runs'][0]['repeat']
    }) do |path, _directory|
      assert_invalid(path, 'duplicate run')
    end
  end

  def test_rejects_wrong_prompt_mode_and_nonmatching_generation_count
    mutations = [
      ['prompt_tokens', 'prompt_tokens must equal 128'],
      ['mode', 'mode must equal "greedy"'],
      ['generation_tokens', 'capture generated 1024, expected 1152']
    ]
    mutations.each do |field, message|
      with_manifest(mutate: lambda { |manifest, _|
        manifest['runs'][0][field] = field == 'prompt_tokens' ? 129 : field == 'mode' ? 'sampled' : 1_152
      }) do |path, _directory|
        assert_invalid(path, message)
      end
    end
  end

  def test_rejects_non_native_capture_and_tampered_window_report
    with_manifest(mutate: lambda { |manifest, directory|
      rows_path = File.join(directory, manifest['runs'][0]['status_snapshots'])
      rows = File.readlines(rows_path).map { |line| JSON.parse(line) }
      rows[2]['source'] = 'synthetic'
      File.write(rows_path, rows.map { |row| JSON.generate(row) }.join("\n") + "\n")
    }) do |path, _directory|
      assert_invalid(path, 'source must be native_status')
    end
    with_manifest(mutate: lambda { |manifest, directory|
      report_path = File.join(directory, manifest['runs'][0]['window_report'])
      report = JSON.parse(File.read(report_path))
      report['full_run_tok_per_second'] += 1.0
      File.write(report_path, JSON.generate(report))
    }) do |path, _directory|
      assert_invalid(path, 'does not match native snapshots')
    end
  end

  def test_rejects_bad_exactness_memory_swap_and_process_receipts
    cases = [
      ['exactness', ->(run) { run['exactness']['passed'] = false }, 'exactness.passed must equal true'],
      ['footprint', ->(run) { run['footprint']['peak_phys_footprint_bytes'] = IQ3AcceptanceMatrix::FOOTPRINT_LIMIT_BYTES + 1 }, 'exceeds 17.5 GiB'],
      ['swap', ->(run) { run['swap']['after_bytes'] += 1 }, 'host swap grew'],
      ['process', ->(run) { run['process']['count'] = 2 }, 'process.count must equal 1']
    ]
    cases.each do |_name, change, message|
      with_manifest(mutate: ->(manifest, _) { change.call(manifest['runs'][0]) }) do |path, _directory|
        assert_invalid(path, message)
      end
    end
  end

  def test_rejects_missing_receipt_and_nonpositive_pid
    with_manifest(mutate: ->(manifest, _) { manifest['runs'][0]['process']['pids'] = [0] }) do |path, _directory|
      assert_invalid(path, 'one positive PID')
    end
    with_manifest(mutate: lambda { |manifest, _|
      manifest['device']['receipt'] = 'missing-device.txt'
    }) do |path, _directory|
      assert_invalid(path, 'does not exist')
    end
  end

  def test_47_path_gate_rejects_synthetic_predictor_and_low_recall
    with_manifest(predictor_kind: 'synthetic_61_5_54_75') do |path, _directory|
      assert_invalid(path, 'synthetic is not accepted')
    end
    with_manifest(predictor_kind: 'real_80_70', recall: 0.79, precision: 0.70,
                  device_rate: 4.95) do |path, _directory|
      report = audit(path)
      assert report.fetch(:floor_42_pass)
      refute report.fetch(:predictor_47_gate_pass)
      assert_equal 'real predictor is below 80/70 recall/precision', report.fetch(:predictor_47_gate_reason)
    end
  end

  def test_47_requires_the_eight_cell_median_even_when_long_context_47_is_waived
    with_manifest(mutate: lambda { |manifest, directory|
      manifest['runs'].each_with_index do |row, index|
        next if %w[C0 C0s C1 C1s].include?(row['cell'])

        row['compute_envelope_tps'] = 47.0
        status_path = File.join(directory, row['status_snapshots'])
        rows = status_rows(rate_ms: 3_000, request_id: 700 + index)
        File.write(status_path, rows.map { |item| JSON.generate(item) }.join("\n") + "\n")
        report = IQ3StatusWindowAudit.audit(status_path)
        File.write(File.join(directory, row['window_report']), JSON.generate(report))
      end
    }) do |path, _directory|
      report = audit(path)
      assert report.fetch(:target_47_primary_cells_pass)
      assert_empty report.fetch(:target_47_eligible_long_cells)
      assert_operator report.fetch(:eight_cell_median_tok_per_second), :<, 47.0
      refute report.fetch(:target_47_pass)
    end
  end

  def test_47_predictor_demand_must_fit_the_per_output_byte_budget
    with_manifest(predictor_kind: 'real_t4', device_rate: 5.2,
                  mutate: ->(manifest, _) { manifest['predictor']['demand_bytes'] = 13_620_000_001 }) do |path, _directory|
      report = audit(path)
      assert report.fetch(:floor_42_pass)
      refute report.fetch(:predictor_47_gate_pass)
      assert_equal 'real T4 demand exceeds 13.62 GB', report.fetch(:predictor_47_gate_reason)
    end
  end

  def test_47_group_path_charges_all_physical_bytes_and_rate
    with_manifest(predictor_kind: 'grouped_source', physical_bytes: 13_620_000_000,
                  predictor_rate: 5.2, device_rate: 5.2) do |path, _directory|
      report = audit(path)
      assert report.fetch(:predictor_47_gate_pass)
      assert report.fetch(:target_47_pass)
    end
    with_manifest(predictor_kind: 'grouped_source', physical_bytes: 13_620_000_001,
                  predictor_rate: 5.2, device_rate: 5.2) do |path, _directory|
      report = audit(path)
      refute report.fetch(:predictor_47_gate_pass)
      refute report.fetch(:target_47_pass)
    end
  end

  def test_42_can_use_the_group_fallback_only_when_bytes_and_wall_fit
    with_manifest(profile: '60/3,500', device_rate: 4.0, predictor_kind: 'grouped_source',
                  physical_bytes: 15_240_000_000, predictor_rate: 5.3) do |path, _directory|
      report = audit(path)
      assert report.fetch(:device_42_gate_pass)
      assert report.fetch(:floor_42_pass)
    end
    with_manifest(profile: '60/3,500', device_rate: 4.0, predictor_kind: 'grouped_source',
                  physical_bytes: 15_240_000_000, predictor_rate: 4.9) do |path, _directory|
      report = audit(path)
      refute report.fetch(:device_42_gate_pass)
      refute report.fetch(:floor_42_pass)
    end
  end

  def test_47_needs_3_584_profile_and_measured_phase_plan
    with_manifest(profile: '60/3,500', device_rate: 5.2) do |path, _directory|
      report = audit(path)
      assert report.fetch(:floor_42_pass)
      refute report.fetch(:predictor_47_gate_pass)
      assert_equal 'the selected profile is not 60/3,584', report.fetch(:predictor_47_gate_reason)
    end
    with_manifest(mutate: ->(manifest, _) { manifest['memory']['phase_plan_pass'] = false }) do |path, _directory|
      assert_invalid(path, 'memory.phase_plan_pass must equal true')
    end
  end

  def test_cli_emits_report_and_returns_failure_when_42_floor_misses
    with_manifest(rate_ms: 3_100) do |path, _directory|
      stdout, stderr, status = Open3.capture3(RbConfig.ruby, TOOL, '--manifest', path)
      assert_equal 1, status.exitstatus, stderr
      report = JSON.parse(stdout)
      refute report.fetch('floor_42_pass')
    end
  end
end
