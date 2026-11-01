# frozen_string_literal: true

require 'minitest/autorun'
require 'json'
require 'stringio'

require_relative '../tools/iq3_storage_sample'

class IQ3StorageSampleTest < Minitest::Test
  def identity_info(id = 'disk0')
    {
      'DeviceIdentifier' => id,
      'WholeDisk' => true,
      'Internal' => true,
      'SolidState' => true,
      'Removable' => false,
      'RemovableMedia' => false,
      'MediaName' => 'APPLE SSD TEST',
      'DeviceTreePath' => 'IODeviceTree:/arm-io/ans/StorageController'
    }
  end

  def driver(path_name, read_bytes, write_bytes = 0, registry_id = 7)
    { 'IOObjectClass' => 'IOEmbeddedNVMeBlockDevice',
      'IORegistryEntryName' => path_name,
      'IORegistryEntryChildren' => {
        'IOObjectClass' => 'IOBlockStorageDriver',
        'IORegistryEntryName' => 'IOBlockStorageDriver',
        'IORegistryEntryID' => registry_id,
        'Statistics' => { 'Bytes (Read)' => read_bytes, 'Bytes (Write)' => write_bytes }
      } }
  end

  def tree(*drivers)
    { 'IOObjectClass' => 'IORegistryEntry', 'IORegistryEntryName' => 'Root',
      'IORegistryEntryChildren' => drivers }
  end

  def selected_tree(read_bytes = 1234, write_bytes = 987_654_321)
    tree(driver('OtherController', 999), driver('StorageController', read_bytes, write_bytes))
  end

  def test_selects_exact_whole_device_provider_and_read_counter_only
    identity = IQ3StorageSample.device_identity!(identity_info, 'disk0')
    selected = IQ3StorageSample.select_counter!(selected_tree, identity)
    assert_equal 1234, selected[:read_bytes]
    assert_equal 7, selected[:registry_id]
    assert_includes selected[:provider_names], 'StorageController'
    refute_includes selected[:provider_names], 'OtherController'
  end

  def test_requires_unique_matching_device_driver
    identity = IQ3StorageSample.device_identity!(identity_info, 'disk0')
    error = assert_raises(IQ3StorageSample::Error) do
      IQ3StorageSample.select_counter!(tree(driver('OtherController', 10)), identity)
    end
    assert_match(/found 0/, error.message)

    ambiguous = tree(driver('StorageController', 10, 0, 1), driver('StorageController', 20, 0, 2))
    error = assert_raises(IQ3StorageSample::Error) { IQ3StorageSample.select_counter!(ambiguous, identity) }
    assert_match(/found 2/, error.message)
  end

  def test_refuses_missing_or_noninteger_bytes_read_counter
    identity = IQ3StorageSample.device_identity!(identity_info, 'disk0')
    missing = driver('StorageController', 10).dig('IORegistryEntryChildren')
    missing['Statistics'].delete('Bytes (Read)')
    error = assert_raises(IQ3StorageSample::Error) do
      IQ3StorageSample.select_counter!(tree({ 'IOObjectClass' => 'IOEmbeddedNVMeBlockDevice',
        'IORegistryEntryName' => 'StorageController', 'IORegistryEntryChildren' => missing }), identity)
    end
    assert_match(/counter is missing/, error.message)

    noninteger = driver('StorageController', 10).dig('IORegistryEntryChildren')
    noninteger['Statistics']['Bytes (Read)'] = '10 MB'
    error = assert_raises(IQ3StorageSample::Error) do
      IQ3StorageSample.select_counter!(tree({ 'IOObjectClass' => 'IOEmbeddedNVMeBlockDevice',
        'IORegistryEntryName' => 'StorageController', 'IORegistryEntryChildren' => noninteger }), identity)
    end
    assert_match(/not an integer byte count/, error.message)
  end

  def test_requires_whole_internal_nonremovable_ssd_identity
    [
      identity_info.merge('WholeDisk' => false),
      identity_info.merge('Internal' => false),
      identity_info.merge('SolidState' => false),
      identity_info.merge('RemovableMedia' => true)
    ].each do |info|
      assert_raises(IQ3StorageSample::Error) { IQ3StorageSample.device_identity!(info, 'disk0') }
    end
  end

  def test_counter_delta_is_bytes_and_reset_never_becomes_positive_traffic
    assert_equal({ delta_bytes: 50, counter_reset: false }, IQ3StorageSample.counter_delta(100, 150))
    assert_equal({ delta_bytes: nil, counter_reset: true }, IQ3StorageSample.counter_delta(150, 12))
    [1.5, '4096', -1, true].each do |invalid|
      assert_raises(IQ3StorageSample::Error) { IQ3StorageSample.counter_delta(0, invalid) }
    end
  end

  def test_capture_is_bounded_timestamped_and_marks_counter_reset
    output = StringIO.new
    snapshots = [100, 160, 4].map do |bytes|
      { registry_id: 7, provider_path: [{ class: 'IOBlockStorageDriver', name: 'IOBlockStorageDriver' }],
        counter_bytes: bytes }
    end
    waits = []
    wall_times = %w[2026-11-01T00:00:00Z 2026-11-01T00:00:01Z 2026-11-01T00:00:02Z].each
    mono_times = [1000, 1_000_001_000, 2_000_001_000].each
    IQ3StorageSample.capture(device: 'disk0', count: 3, interval_ms: 1000,
      writer: output, sleep_fn: ->(s) { waits << s },
      wall_clock: -> { wall_times.next }, monotonic_clock: -> { mono_times.next },
      device_info_reader: ->(_id) { identity_info },
      sample_reader: ->(_id, _identity) { snapshots.shift })

    records = output.string.lines.map { |line| JSON.parse(line) }
    assert_equal 'system-wide selected whole physical-device block I/O; includes other processes and kernel activity', records[0]['scope']
    assert_equal false, records[0]['process_attribution']
    assert_equal 'disk0', records[0].dig('device', 'device_identifier')
    assert_equal [nil, 60, nil], records[1..3].map { |r| r['delta_bytes'] }
    assert_equal [nil, false, true], records[1..3].map { |r| r['counter_reset'] }
    assert_equal 'IOBlockStorageDriver', records[1].dig('provider_path', -1, 'class')
    assert_equal [1000, 1_000_001_000, 2_000_001_000], records[1..3].map { |r| r['monotonic_ns'] }
    assert_equal [1.0, 1.0], waits
    assert_equal({ 'type' => 'end', 'events' => 3, 'dropped' => 0, 'truncated' => false }, records.last)
    refute records[0].key?('read_plus_write_bytes')
    refute records[1].key?('bytes_per_second')
  end

  def test_rejects_unbounded_or_invalid_capture_arguments
    [[nil, 1], ['disk0s2', 1], ['disk0', 0], ['disk0', 3601]].each do |device, count|
      assert_raises(IQ3StorageSample::Error) do
        IQ3StorageSample.capture(device: device, count: count, interval_ms: 1000,
          device_info_reader: ->(_) { raise 'must not read device' })
      end
    end
    assert_raises(IQ3StorageSample::Error) do
      IQ3StorageSample.capture(device: 'disk0', count: 62, interval_ms: 60_000,
        device_info_reader: ->(_) { raise 'duration guard should reject before sampling' })
    end
  end

  def test_refuses_to_join_a_replaced_driver_into_one_counter_series
    output = StringIO.new
    ids = [7, 8].each
    error = assert_raises(IQ3StorageSample::Error) do
      IQ3StorageSample.capture(device: 'disk0', count: 2, interval_ms: 1,
        writer: output, sleep_fn: ->(_) {},
        device_info_reader: ->(_) { identity_info },
        sample_reader: ->(_id, _identity) do
          { registry_id: ids.next, provider_path: [], counter_bytes: 100 }
        end)
    end
    assert_match(/identity changed/, error.message)
    refute output.string.lines.any? { |line| JSON.parse(line)['type'] == 'end' }
  end
end
