#!/usr/bin/env ruby
# frozen_string_literal: true

# Samples a process's macOS physical footprint (the number the 18 GiB guard
# and the memory budget are judged on) through /usr/bin/footprint, which
# reports phys_footprint, unlike ru_maxrss. Writes one JSON object per line.
#
#   ruby phase_footprint.rb PID OUT.jsonl [INTERVAL_SECONDS]
#
# Each sample: wall time, elapsed milliseconds, footprint bytes, and the
# categories footprint attributes it to. The categories that matter to this
# project are IOAccelerator (Metal buffers) and the malloc/data families;
# all are kept so the ledger can be re-derived without another run.

require "json"
require "open3"
require "tempfile"
require "time"

pid = Integer(ARGV.fetch(0))
out_path = ARGV.fetch(1)
interval = Float(ARGV.fetch(2, "0.5"))
start = Process.clock_gettime(Process::CLOCK_MONOTONIC)

File.open(out_path, "w") do |out|
  loop do
    alive = begin
      Process.kill(0, pid)
      true
    rescue Errno::ESRCH
      false
    end
    break unless alive

    sample = nil
    Tempfile.create(["footprint", ".json"]) do |file|
      file.close
      ok = system("/usr/bin/footprint", "-j", file.path, pid.to_s,
                  out: File::NULL, err: File::NULL)
      if ok && File.size?(file.path)
        parsed = JSON.parse(File.read(file.path))
        process = parsed.fetch("processes", []).find { |p| p["pid"] == pid }
        if process
          categories = process.fetch("categories", {})
          sample = {
            "wall" => Time.now.utc.iso8601(3),
            "elapsed_ms" => ((Process.clock_gettime(Process::CLOCK_MONOTONIC) - start) * 1000).round,
            "footprint_bytes" => process["footprint"],
            "page_size" => process["page_size"],
            "categories" => categories,
          }
        end
      end
    end
    out.puts(JSON.generate(sample)) if sample
    out.flush
    sleep(interval)
  end
end
