#!/usr/bin/env ruby
# frozen_string_literal: true

# Bounded, system-wide whole-device read-byte sampler for macOS.
#
# Source: IOBlockStorageDriver.Statistics["Bytes (Read)"], an integer byte
# counter for block requests reaching that device driver. ioreg provides the
# counter; diskutil identifies the selected whole internal SSD and its device
# tree path. This is system-wide device I/O, including background/kernel work,
# not per-process traffic and not NAND/media-internal bytes. No read+write sum,
# logical file reads, service-time sum, or throughput is reported.
#
# Usage: iq3_storage_sample.rb --device disk0 --count 5 --interval-ms 1000
# Output is JSONL. Counter decreases are marked reset=true with delta_bytes
# null; the sampler never turns a reset into a positive read delta.

require 'json'
require 'open3'
require 'optparse'
require 'time'

module IQ3StorageSample
  module_function

  MAX_SAMPLES = 3600
  MAX_INTERVAL_MS = 60_000
  MAX_CAPTURE_SECONDS = 3600

  class Error < StandardError; end

  def command!(*argv, stdin_data: nil)
    stdout, stderr, status = Open3.capture3(*argv, stdin_data: stdin_data)
    raise Error, "#{argv.first} failed (#{status.exitstatus}): #{stderr.strip}" unless status.success?
    stdout
  end

  def plist_json!(xml)
    JSON.parse(command!('plutil', '-convert', 'json', '-o', '-', '-', stdin_data: xml))
  rescue JSON::ParserError => e
    raise Error, "invalid plist JSON conversion: #{e.message}"
  end

  def device_identity!(device_info, requested_id)
    raise Error, 'diskutil info result must be an object' unless device_info.is_a?(Hash)
    required = %w[DeviceIdentifier MediaName DeviceTreePath]
    missing = required.reject { |key| device_info[key].is_a?(String) && !device_info[key].empty? }
    raise Error, "diskutil info missing #{missing.join(', ')}" unless missing.empty?
    raise Error, 'selected device identifier differs from request' unless device_info['DeviceIdentifier'] == requested_id
    raise Error, 'selected device is not a whole disk' unless device_info['WholeDisk'] == true
    raise Error, 'selected device is not internal solid state media' unless device_info['Internal'] == true && device_info['SolidState'] == true
    raise Error, 'selected device is removable' unless device_info['Removable'] == false && device_info['RemovableMedia'] == false

    tree_leaf = device_info['DeviceTreePath'].split('/').last.to_s.sub(/@.*/, '')
    raise Error, 'device tree path has no stable leaf' if tree_leaf.empty?
    {
      device_identifier: requested_id,
      media_name: device_info['MediaName'],
      device_tree_path: device_info['DeviceTreePath'],
      tree_leaf: tree_leaf,
      whole_disk: true,
      internal: true,
      solid_state: true,
      removable: false
    }
  end

  # ioreg -a -r -c IOBlockStorageDriver -t returns small nested ancestor trees.
  # Carry the ancestor path to tie a driver counter to diskutil's device-tree
  # path; require one and only one matching block driver.
  def block_drivers(tree)
    found = []
    walk = lambda do |value, path|
      case value
      when Hash
        node = value
        next_path = path + [node]
        if node['IOObjectClass'] == 'IOBlockStorageDriver'
          stats = node['Statistics']
          found << {
            registry_id: node['IORegistryEntryID'],
            provider_path: next_path.map do |part|
              { class: part['IOObjectClass'], name: part['IORegistryEntryName'] }
            end,
            provider_names: next_path.map { |part| part['IORegistryEntryName'] }.compact,
            read_bytes: stats.is_a?(Hash) ? stats['Bytes (Read)'] : nil
          }
        end
        node.each_value { |child| walk.call(child, next_path) }
      when Array
        value.each { |child| walk.call(child, path) }
      end
    end
    walk.call(tree, [])
    found
  end

  def select_counter!(tree, identity)
    drivers = block_drivers(tree).select do |driver|
      driver[:provider_names].include?(identity.fetch(:tree_leaf))
    end
    raise Error, "expected one block driver for #{identity.fetch(:device_identifier)} (#{identity.fetch(:tree_leaf)}); found #{drivers.length}" unless drivers.length == 1
    driver = drivers.first
    raise Error, 'block driver has no registry identity' unless driver[:registry_id].is_a?(Integer) && driver[:registry_id] >= 0
    unless driver[:read_bytes].is_a?(Integer) && driver[:read_bytes] >= 0
      raise Error, 'block driver Bytes (Read) counter is missing or not an integer byte count'
    end
    driver
  end

  def counter_delta(previous, current)
    [previous, current].each do |value|
      raise Error, 'counter values must be nonnegative integers in bytes' unless value.is_a?(Integer) && value >= 0
    end
    if current < previous
      { delta_bytes: nil, counter_reset: true }
    else
      { delta_bytes: current - previous, counter_reset: false }
    end
  end

  def read_device_info(device)
    plist = command!('diskutil', 'info', '-plist', "/dev/#{device}")
    plist_json!(plist)
  end

  def read_ioreg_tree
    plist = command!('ioreg', '-a', '-r', '-c', 'IOBlockStorageDriver', '-t')
    plist_json!(plist)
  end

  def sample_once(device, identity)
    driver = select_counter!(read_ioreg_tree, identity)
    {
      registry_id: driver[:registry_id],
      provider_path: driver[:provider_path],
      counter_bytes: driver[:read_bytes]
    }
  end

  def header(identity)
    {
      type: 'begin', version: 1,
      source: 'IOKit IOBlockStorageDriver Statistics / Bytes (Read)',
      counter_unit: 'bytes',
      scope: 'system-wide selected whole physical-device block I/O; includes other processes and kernel activity',
      process_attribution: false,
      media_internal_traffic_attributed: false,
      device: identity.reject { |key, _value| key == :tree_leaf }
    }
  end

  def record(identity, sample, previous, timestamp_utc:, monotonic_ns:)
    delta = previous.nil? ? { delta_bytes: nil, counter_reset: nil } : counter_delta(previous, sample[:counter_bytes])
    {
      type: 'sample', timestamp_utc: timestamp_utc, monotonic_ns: monotonic_ns,
      device_identifier: identity.fetch(:device_identifier),
      registry_id: sample.fetch(:registry_id),
      provider_path: sample.fetch(:provider_path),
      cumulative_read_bytes: sample.fetch(:counter_bytes),
      delta_bytes: delta[:delta_bytes], counter_reset: delta[:counter_reset],
      counter_unit: 'bytes', scope: 'system-wide-device'
    }
  end

  def capture(device:, count:, interval_ms:, writer: $stdout, sleep_fn: ->(seconds) { sleep(seconds) },
              wall_clock: -> { Time.now.utc.iso8601(9) }, monotonic_clock: -> { (Process.clock_gettime(Process::CLOCK_MONOTONIC) * 1_000_000_000).round },
              device_info_reader: ->(id) { read_device_info(id) },
              sample_reader: ->(id, identity) { sample_once(id, identity) })
    unless device.is_a?(String) && device.match?(/\Adisk\d+\z/)
      raise Error, 'device must be a whole-disk BSD identifier such as disk0'
    end
    raise Error, "count must be an integer from 1 to #{MAX_SAMPLES}" unless count.is_a?(Integer) && count.between?(1, MAX_SAMPLES)
    raise Error, "interval must be an integer from 1 to #{MAX_INTERVAL_MS} ms" unless interval_ms.is_a?(Integer) && interval_ms.between?(1, MAX_INTERVAL_MS)
    raise Error, 'capture duration exceeds one hour' if (count - 1) * interval_ms > MAX_CAPTURE_SECONDS * 1000

    identity = device_identity!(device_info_reader.call(device), device)
    capture_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    writer.puts(JSON.generate(header(identity)))
    previous = nil
    registry_id = nil
    count.times do |index|
      sleep_fn.call(interval_ms / 1000.0) if index.positive?
      sample = sample_reader.call(device, identity)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) - capture_started > MAX_CAPTURE_SECONDS
        raise Error, 'capture exceeded one hour; incomplete output intentionally has no end marker'
      end
      if registry_id && sample[:registry_id] != registry_id
        raise Error, 'block driver identity changed during capture; refusing to combine counters'
      end
      registry_id = sample[:registry_id]
      writer.puts(JSON.generate(record(identity, sample, previous,
        timestamp_utc: wall_clock.call, monotonic_ns: monotonic_clock.call)))
      previous = sample[:counter_bytes]
    end
    writer.puts(JSON.generate(type: 'end', events: count, dropped: 0, truncated: false))
    writer
  end

  def run(argv)
    options = { count: 5, interval_ms: 1000 }
    parser = OptionParser.new do |o|
      o.banner = 'Usage: iq3_storage_sample.rb --device disk0 [--count N] [--interval-ms N]'
      o.on('--device BSD_ID', 'Whole physical internal SSD, e.g. disk0') { |v| options[:device] = v }
      o.on('--count N', Integer, 'Number of counter snapshots, 1..3600 (default 5)') { |v| options[:count] = v }
      o.on('--interval-ms N', Integer, 'Sample interval in ms, 1..60000 (default 1000)') { |v| options[:interval_ms] = v }
    end
    parser.parse!(argv)
    raise parser.to_s unless options[:device] && argv.empty?
    capture(device: options[:device], count: options[:count], interval_ms: options[:interval_ms])
  end
end

if $PROGRAM_NAME == __FILE__
  begin
    IQ3StorageSample.run(ARGV)
  rescue StandardError => e
    warn e.message
    exit 1
  end
end
