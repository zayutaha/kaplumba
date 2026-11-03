require 'json';require 'zlib'
require '/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_cache_optimizer.rb'
eval(File.read('/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-read-ahead-42-47tps/evidence/t5-feasibility-20261103/oracle-expert-cache.rb').split('pools={};').first, TOPLEVEL_BINDING)
g=JSON.parse(File.read(IQ3LayoutBytes::DEFAULT_INPUT));calc=IQ3LayoutBytes::Calculator.new(g);status=JSON.parse(File.read(ARGV.fetch(1))); layouts={}
status.fetch('streamed_experts').fetch('cache_pools').each{|p|l=g.fetch('layouts').find{|v|v.fetch('formats')==p.fetch('formats')};raise 'missing layout' unless l;layouts[p['id']]=l}
pools={};routes={};access=Hash.new{|h,k|h[k]=[]}
Zlib::GzipReader.open(ARGV.fetch(0)){|f|f.each_line{|s|x=JSON.parse(s);next unless x['type']=='event';case x['kind'];when 'pool_init';pools[x['pool']]={slots:x['slots'],bytes:x['arena_bytes'],blocks:x['blocks']};when 'route_begin';routes[x['route']]=x['request']==1&&x['phase']=='decode';when 'route_hit','route_miss';next unless routes[x['route']];access[x['pool']]<<x['block']*512+x['expert'];end}}
[1.0,1.1,1.2,1.3,1.4,1.5].each do |factor|
 bytes=0; arena=0; total_misses=0
 pools.each{|pool,p|cap=access.key?(pool) ? [(p[:slots]*factor).round,p[:blocks].size*512].min : p[:slots];arena+=calc.send(:arena_bytes,layouts.fetch(pool),cap)}
 access.each do |pool,seq|
  cap=[(pools[pool][:slots]*factor).round,pools[pool][:blocks].size*512].min;n=seq.length;nextpos=Array.new(n);future={}
  (n-1).downto(0){|i|k=seq[i];nextpos[i]=future.fetch(k,n+1);future[k]=i}
  resident={};heap=Heap.new;miss=0
  seq.each_with_index do |key,i|
   unless resident.key?(key)
    if resident.size>=cap
     loop do
      old=heap.pop;raise 'empty heap' unless old
      if resident[old[1]]==old[0];resident.delete(old[1]);break;end
     end
     miss+=1
    end
   end
   resident[key]=nextpos[i];heap.push([nextpos[i],key])
  end
  total_misses+=miss;bytes+=miss*IQ3LayoutCacheOptimizer.source_expert_bytes(layouts.fetch(pool),g)
 end
 puts "factor=#{factor} arena_bytes=#{arena} oracle_payload_bytes=#{bytes} payload_mb_per_output=#{(bytes/1024.0/1e6).round(3)} implied_tps_at_3_35=#{(3.35e9*1024/bytes).round(2)} misses=#{total_misses}"
 STDOUT.flush
end
