require 'json'
require 'zlib'
require '/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_cache_optimizer.rb'
geometry=JSON.parse(File.read(IQ3LayoutBytes::DEFAULT_INPUT))
status=JSON.parse(File.read(ARGV.fetch(1)))
source_by_pool={}
status.fetch('streamed_experts').fetch('cache_pools').each do |pool|
 layout=geometry.fetch('layouts').find{|l|l.fetch('formats')==pool.fetch('formats')}
 raise 'unknown pool layout' unless layout
 source_by_pool[pool.fetch('id')]=IQ3LayoutCacheOptimizer.source_expert_bytes(layout,geometry)
end
class Heap
 def initialize;@h=[];end
 def push(x)
  h=@h;i=h.length;h<<x
  while i>0;p=(i-1)/2;break if h[p][0]>=x[0];h[i]=h[p];i=p;end
  h[i]=x
 end
 def pop
  h=@h;root=h[0];last=h.pop;return root if h.empty?
  i=0;while (l=i*2+1)<h.length;r=l+1;c=(r<h.length&&h[r][0]>h[l][0]) ? r : l;break if h[c][0]<=last[0];h[i]=h[c];i=c;end;h[i]=last;root
 end
end
pools={}; routes={}; access=Hash.new{|h,k|h[k]=[]}; actual=Hash.new(0)
Zlib::GzipReader.open(ARGV.fetch(0)) do |f|
 f.each_line do |s|
  x=JSON.parse(s);next unless x['type']=='event'
  case x['kind']
  when 'pool_init';pools[x['pool']]={slots:x['slots'],bytes:x['arena_bytes']}
  when 'route_begin';routes[x['route']]=x['request']==1&&x['phase']=='decode'
  when 'route_hit','route_miss'
   next unless routes[x['route']];pool=x['pool'];access[pool]<<x['block']*512+x['expert'];actual[pool]+=1 if x['kind']=='route_miss'
  end
 end
end
sum_actual=0;sum_oracle=0;weight_actual=0.0;weight_oracle=0.0
access.sort.each do |pool,seq|
 cap=pools.fetch(pool).fetch(:slots);n=seq.length;nextpos=Array.new(n);future={}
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
 unit=source_by_pool.fetch(pool).to_f;sum_actual+=actual[pool];sum_oracle+=miss;weight_actual+=actual[pool]*unit;weight_oracle+=miss*unit
 puts "pool=#{pool} cap=#{cap} accesses=#{n} measured_misses=#{actual[pool]} oracle_misses=#{miss} source_bytes_per_expert=#{unit.round}"
end
puts "TOTAL actual_misses=#{sum_actual} oracle_misses=#{sum_oracle} actual_source_payload_proxy=#{weight_actual.round} oracle_source_payload_proxy=#{weight_oracle.round} proxy_reduction_pct=#{(100*(1-weight_oracle/weight_actual)).round(2)}"
