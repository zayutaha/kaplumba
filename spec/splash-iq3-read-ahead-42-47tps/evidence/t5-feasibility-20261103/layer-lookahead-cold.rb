require 'json'
require 'zlib'
require 'set'
distance=Integer(ENV.fetch('LOOKAHEAD','4'));raise 'invalid distance' unless (1..16).include?(distance)
routes={};groups={};slotmap={};snapshots={};block_pool={};times={}
Zlib::GzipReader.open(ARGV.fetch(0)){|f|f.each_line do |line|
 x=JSON.parse(line);next unless x['type']=='event'
 case x['kind']
 when 'pool_init';x['blocks'].each{|b|block_pool[b]=x['pool']}
 when 'slot_claim';slotmap[[x['pool'],x['slot']]]=nil
 when 'slot_published';slotmap[[x['pool'],x['slot']]]=[x['block'],x['expert']]
 when 'route_begin'
  req=x['request'];next unless [1,2].include?(req)&&x['phase']=='decode'
  key=[req,x['cycle'],x['block']];routes[x['route']]=key;groups[key]||={all:Set.new,miss:Set.new};times[key]=x['timestamp_ns']
 when 'route_hit','route_miss'
  key=routes[x['route']];next unless key;groups[key][:all].add(x['expert']);groups[key][:miss].add(x['expert']) if x['kind']=='route_miss'
 when 'route_end'
  key=routes[x['route']];next unless key && key[2] <= 47-distance
  bits="\0".b*(48*64);slotmap.each_value{|pair|next unless pair;b,e=pair;i=b*64+e/8;bits.setbyte(i,bits.getbyte(i)|(1<<(e%8)))}
  snapshots[key]=bits;times[[*key,'end']]=x['timestamp_ns']
 end
end}
source=[2176000,1510400,1971200,1715200,2329600,1868800,2662400]
pop=Hash.new{|h,b|h[b]=Hash.new(0)};conditional=Hash.new{|h,b|h[b]=Hash.new{|j,f|j[f]=Hash.new(0)}}
ks=[1,2,4,8,10];scores=Hash.new{|h,k|h[k]={routes:0,miss:0,covered:Hash.new(0),candidates:Hash.new(0),demand_bytes:0,matched_bytes:Hash.new(0),candidate_bytes:Hash.new(0),lead:[]}}
[1,2].each do |request|
 groups.keys.select{|r,c,b|r==request}.map{|r,c,b|c}.uniq.sort.each do |cycle|
  entries=(distance..47).map{|b|g=groups[[request,cycle,b]];fg=groups[[request,cycle,b-distance]];bits=snapshots[[request,cycle,b-distance]];g&&fg&&bits ? [b,g,fg[:all].first(16),bits] : nil}.compact
  if request==2 || cycle>=64
   tag=request==1 ? 'online_after64' : 'held_out_frozen'
   entries.each do |block,g,features,bits|
    resident=->(e){(bits.getbyte(block*64+e/8)&(1<<(e%8)))!=0};desired=g[:miss].reject{|e|resident.call(e)}.to_set;next if desired.empty?
    unit=source.fetch(block_pool.fetch(block)); baseline=pop[block].sort_by{|e,c|[-c,e]}.map(&:first).reject{|e|resident.call(e)}
    counts=Hash.new(0);features.each{|f|conditional[block][f].each{|e,c|counts[e]+=c}}
    predicted=counts.sort_by{|e,c|[-c,e]}.map(&:first).reject{|e|resident.call(e)}
    [[:frequency,baseline],[:earlier,predicted]].each do |mode,list|
     a=scores[[tag,mode]];a[:routes]+=1;a[:miss]+=desired.size;a[:demand_bytes]+=desired.size*unit
     start=times[[request,cycle,block-distance,'end']];finish=times[[request,cycle,block]];a[:lead]<<((finish-start)/1e6) if start&&finish&&finish>=start
     ks.each{|k|sel=list.first(k);matched=sel.count{|e|desired.include?(e)};a[:candidates][k]+=sel.size;a[:covered][k]+=matched;a[:candidate_bytes][k]+=sel.size*unit;a[:matched_bytes][k]+=matched*unit}
    end
   end
  end
  if request==1
   entries.each{|block,g,features,bits|g[:miss].each{|expert|pop[block][expert]+=1;features.each{|f|conditional[block][f][expert]+=1}}}
  end
 end
end
puts "lookahead=#{distance} snapshots=#{snapshots.size}"
scores.sort_by{|k,v|k.join}.each do |(tag,mode),a|
 a[:lead].sort!;p50=a[:lead][a[:lead].size/2];puts "#{tag} #{mode} routes=#{a[:routes]} miss=#{a[:miss]} demand_gb=#{(a[:demand_bytes]/1e9).round(3)} observed_trace_lead_p50_ms=#{p50.round(3)} " + ks.map{|k|"k#{k}:recall=#{(100.0*a[:matched_bytes][k]/a[:demand_bytes]).round(2)}%,precision=#{(100.0*a[:matched_bytes][k]/a[:candidate_bytes][k]).round(2)}%,candidate_gb=#{(a[:candidate_bytes][k]/1e9).round(3)}"}.join(' ')
end
