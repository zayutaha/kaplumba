require 'json'
require 'zlib'
require 'set'
routes={}; groups={}
Zlib::GzipReader.open(ARGV.fetch(0)){|f|f.each_line do |line|
 x=JSON.parse(line);next unless x['type']=='event'
 if x['kind']=='route_begin'
  request=x['request'];next unless [1,2].include?(request)&&x['phase']=='decode'
  key=[request,x['cycle'],x['block']]; routes[x['route']]=key;groups[key]||={all:Set.new,miss:Set.new}
 elsif x['kind']=='route_hit'||x['kind']=='route_miss'
  key=routes[x['route']];next unless key
  groups[key][:all].add(x['expert']);groups[key][:miss].add(x['expert']) if x['kind']=='route_miss'
 end
end}
[1,2].each do |request|
 [1,2,4,8,16].each do |depth|
  n=0; misses=0;covered=0;candidates=0
  groups.each do |key,v|
   r,cycle,block=key;next unless r==request && cycle>=depth
   previous=(1..depth).map{|j|groups[[r,cycle-j,block]]};next if previous.any?(&:nil?)
   predicted=previous.reduce(Set.new){|s,z|s|z[:all]};n+=1;misses+=v[:miss].size;covered+=(v[:miss]&predicted).size;candidates+=predicted.size
  end
  puts "request=#{request} lookback=#{depth} routes=#{n} missing_experts=#{misses} predicted_hits=#{covered} recall_pct=#{(100.0*covered/misses).round(2)} naive_candidates=#{candidates} naive_precision_pct=#{(100.0*covered/candidates).round(2)}"
 end
end
