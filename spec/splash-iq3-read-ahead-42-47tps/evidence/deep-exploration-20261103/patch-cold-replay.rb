source=File.read(ARGV.fetch(0))
marker="    cycle_history = {}\n"
insert=<<'CODE'
    # Pre-index eventual miss keys solely to audit residency at feature time.
    future_misses = Hash.new { |h, k| h[k] = {} }
    each_json(path, 'slot trace prepass') do |r, _line|
      next unless r['type'] == 'event' && r['kind'] == 'route_miss'
      key = [r['request'].to_s, r['cycle'], r['block']]
      future_misses[key][[r['block'], r['pool'], r['expert']]] = true
    end
CODE
raise 'missing prepass marker' unless source.include?(marker)
source=source.sub(marker,insert+marker)
marker2="          snapshots[q[:pair][:number]] = {\n"
insert2=<<'CODE'
          # Include all eventual misses, not only predicted candidates, so
          # residency at feature time is measured for the denominator too.
          q[:rows].each do |row|
            future_misses[[row[:request], row[:cycle], q[:pair][:block]]].each_key { |key| keys << key }
          end
          keys.uniq!
CODE
raise 'missing snapshot marker' unless source.include?(marker2)
source=source.sub(marker2,insert2+marker2)
old=<<'CODE'
    pool = block_pool.fetch(block).first
    key = [block, pool, expert]
    return nil if byte_sizes[key].zero? || conflicts[key]
    byte_sizes[key]
CODE
newv=<<'CODE'
    # Pinned model native payload by pool. No alignment or device-byte claim.
    sizes = [2176000, 1510400, 1971200, 1715200, 2329600, 1868800, 2662400]
    pool = block_pool.fetch(block).first
    raise Error, 'unknown pool geometry' unless pool.is_a?(Integer) && sizes[pool]
    sizes[pool]
CODE
raise 'missing source-byte marker' unless source.include?(old)
source=source.sub(old,newv)
File.write(ARGV.fetch(1),source)
