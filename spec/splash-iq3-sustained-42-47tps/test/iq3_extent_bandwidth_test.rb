# frozen_string_literal: true

require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'tmpdir'
require 'fileutils'

EXTENT_SPEC_DIR = File.expand_path('..', __dir__)
EXTENT_TOOL = File.join(EXTENT_SPEC_DIR, 'tools', 'iq3_extent_bandwidth.c')
EXTENT_UNIT = File.join(__dir__, 'iq3_extent_bandwidth_unit_test.c')

class Iq3ExtentBandwidthTest < Minitest::Test
  def setup
    @tmpdir = Dir.mktmpdir('iq3-extent-test')
    @binary = File.join(@tmpdir, 'extent-bench')
    @unit_binary = File.join(@tmpdir, 'extent-unit')
    compile(EXTENT_TOOL, @binary)
    compile(EXTENT_UNIT, @unit_binary)
  end

  def teardown
    FileUtils.remove_entry(@tmpdir) if @tmpdir && File.exist?(@tmpdir)
  end

  def compile(source, output)
    _stdout, stderr, status = Open3.capture3(
      'cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2', source, '-o', output,
      '-pthread'
    )
    assert status.success?, "compile failed for #{source}: #{stderr}"
  end

  def test_c_unit_covers_parsing_boundary_short_read_and_hash
    _stdout, stderr, status = Open3.capture3(@unit_binary)
    assert status.success?, "unit checks failed: #{stderr}"
  end

  def test_cli_reads_across_file_boundary_and_reports_hash
    first = (0...(3 * 4096)).map { |i| (i * 3 + 7) & 255 }.pack('C*')
    second = (0...(5 * 4096)).map { |i| (i * 5 + 11) & 255 }.pack('C*')
    first_path = File.join(@tmpdir, 'first.bin')
    second_path = File.join(@tmpdir, 'second.bin')
    File.binwrite(first_path, first)
    File.binwrite(second_path, second)

    stdout, stderr, status = Open3.capture3(
      @binary, first_path, second_path, '2', '8', '--bytes', (4 * 8192).to_s
    )
    assert status.success?, "benchmark failed: #{stderr}"
    values = stdout.strip.split.to_h { |field| field.split('=', 2) }
    assert_equal '32768', values.fetch('measured_bytes')
    assert_equal '32768', values.fetch('verification_bytes')
    assert_equal '65536', values.fetch('physical_bytes')
    assert_equal 'pread_only', values.fetch('timed_pass')
    assert_equal 'PASS', values.fetch('status')
    assert_match(/\A[0-9a-f]{16}\z/, values.fetch('hash_fnv1a64'))
    assert_operator Float(values.fetch('throughput_GBps')), :>, 0.0

    logical = first + second
    expected = fnv1a([0, 3, 2, 1].map { |block| logical.byteslice(block * 8192, 8192) }.join)
    assert_equal format('%016x', expected), values.fetch('hash_fnv1a64')
  end

  def test_cli_rejects_bad_numbers_alignment_and_capacity
    first_path, second_path = fixture_paths
    bad = [
      ['0', '8', '--bytes', '8192'],
      ['-1', '8', '--bytes', '8192'],
      ['1x', '8', '--bytes', '8192'],
      ['1', '0', '--bytes', '8192'],
      ['1', '1', '--bytes', '4096'],
      ['1', '8', '--bytes', '8193'],
      ['1', '8', '--bytes', '40960'],
      ['18446744073709551616', '8', '--bytes', '8192'],
      ['1025', '8', '--bytes', '8192'],
      ['1', '8', '0'],
      ['1', '8', '18446744073709551615']
    ]
    bad.each do |args|
      _stdout, stderr, status = Open3.capture3(@binary, first_path, second_path, *args)
      refute status.success?, "accepted invalid args: #{args.inspect}"
      refute_empty stderr, "missing diagnostic for: #{args.inspect}"
    end
  end

  def test_cli_rejects_unaligned_input_files_and_missing_path
    first_path, second_path = fixture_paths
    unaligned = File.join(@tmpdir, 'unaligned.bin')
    File.binwrite(unaligned, 'x' * 4097)
    _stdout, stderr, status = Open3.capture3(
      @binary, unaligned, second_path, '1', '4', '--bytes', '4096'
    )
    refute status.success?
    assert_match(/multiples of 4 KiB/, stderr)

    _stdout, stderr, status = Open3.capture3(
      @binary, File.join(@tmpdir, 'missing'), second_path, '1', '4', '--bytes', '4096'
    )
    refute status.success?
    refute_empty stderr
  end

  private

  def fixture_paths
    first_path = File.join(@tmpdir, 'small-first.bin')
    second_path = File.join(@tmpdir, 'small-second.bin')
    File.binwrite(first_path, 'a' * 8192)
    File.binwrite(second_path, 'b' * 8192)
    [first_path, second_path]
  end

  def fnv1a(data)
    hash = 14_695_981_039_346_656_037
    data.each_byte do |byte|
      hash ^= byte
      hash = (hash * 1_099_511_628_211) & ((1 << 64) - 1)
    end
    hash
  end
end
