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
# Causal prior-cycle learning only. Cross-request test is frozen after request 1.
pop=Hash.new{|h,b|h[b]=Hash.new(0)}
conditional=Hash.new{|h,b|h[b]=Hash.new{|j,f|j[f]=Hash.new(0)}}
ks=[10,20,40];scores=Hash.new{|h,k|h[k]={routes:0,miss:0,covered:Hash.new(0),candidates:Hash.new(0)}}
[1,2].each do |request|
 cycles=groups.keys.select{|r,c,b|r==request}.map{|r,c,b|c}.uniq.sort
 cycles.each do |cycle|
  early=groups[[request,cycle,0]];next unless early
  features=early[:all].first(16)
  next if features.empty?
  entries=(1..47).map{|block|g=groups[[request,cycle,block]];g ? [block,g] : nil}.compact
  test=(request==2 || cycle>=64)
  if test
   tag=request==1 ? 'online_after64' : 'held_out_frozen'
   entries.each do |block,g|
    next if g[:miss].empty?
    baseline=pop[block].sort_by{|expert,count|[-count,expert]}.map(&:first)
    counts=Hash.new(0)
    features.each{|f|conditional[block][f].each{|expert,count|counts[expert]+=count}}
    predicted=counts.sort_by{|expert,count|[-count,expert]}.map(&:first)
    [[:frequency,baseline],[:early,predicted]].each do |mode,list|
     a=scores[[tag,mode]];a[:routes]+=1;a[:miss]+=g[:miss].size
     ks.each{|k|sel=list.first(k);a[:candidates][k]+=sel.size;a[:covered][k]+=sel.count{|e|g[:miss].include?(e)}}
    end
   end
  end
  if request==1
   entries.each do |block,g|
    g[:miss].each do |expert|
     pop[block][expert]+=1
     features.each{|f|conditional[block][f][expert]+=1}
    end
   end
  end
 end
end
scores.sort_by{|k,v|k.join}.each do |(tag,mode),a|
 puts "#{tag} #{mode} routes=#{a[:routes]} misses=#{a[:miss]} " + ks.map{|k|"k#{k}_recall=#{(100.0*a[:covered][k]/a[:miss]).round(2)}% k#{k}_raw_precision=#{(100.0*a[:covered][k]/a[:candidates][k]).round(2)}%"}.join(' ')
end
