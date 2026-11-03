require 'json';require 'zlib'
ready=Hash.new{|h,b|h[b]="\0".b*64};ready[21]="\xff".b*64;ready[47]="\xff".b*64
snap={}; nclaims=0; npub=0
set=->(block,expert,value){return unless block.is_a?(Integer)&&expert.is_a?(Integer)&&block.between?(0,47)&&expert.between?(0,511);i=expert/8;bit=1<<(expert%8);cur=ready[block].getbyte(i);ready[block].setbyte(i,value ? (cur|bit) : (cur&(~bit&255)))}
Zlib::GzipReader.open(ARGV.fetch(0)){|f|f.each_line do |line|
 x=JSON.parse(line);next unless x['type']=='event'
 case x['kind']
 when 'slot_claim'
  set.call(x['evicted_block'],x['evicted_expert'],false);set.call(x['block'],x['expert'],false);nclaims+=1
 when 'slot_published';set.call(x['block'],x['expert'],true);npub+=1
 when 'route_begin'
  next unless [1,2].include?(x['request'])&&x['phase']=='decode'
  key=[x['request'],x['cycle'],x['block']];raise "duplicate route #{key}" if snap[key];snap[key]=ready[x['block']].dup
 end
end}
puts "snapshots=#{snap.size} claims=#{nclaims} published=#{npub}"
R=Hash.new{|h,k|h[k]={rows:0,missing:0,full:0,top1:0,mass:[],top1mass:0.0,top2mass:0.0,top4mass:0.0,top6mass:0.0}}
Zlib::GzipReader.open(ARGV.fetch(1)){|f|f.each_line do |line|
 x=JSON.parse(line);next unless x['type']=='routes'&&x['phase']=='decode'&&x['row_contexts']&&x['row_contexts'][0]
 req=x['row_contexts'][0][0];next unless [1,2].include?(req)
 verify=x['verify_rows'];next unless verify&&verify.length==1
 block=x['block'];cycle=x['row_contexts'][0][1];bits=snap[[req,cycle,block]]
 bits=ready[block] if [21,47].include?(block)
 raise "missing snapshot #{[req,cycle,block]}" unless bits
 n=verify[0];width=x['top_k']+1;sel=x['selected'];w=x['weight_bits'];raise 'geometry' unless sel.size==x['rows']*width&&w.size==sel.size
 n.times do |r|
  es=sel.slice(r*width,10);ws=w.slice(r*width,10).map{|u|[u].pack('L<').unpack1('e')};raise 'invalid weights' unless ws.all?{|z|z.finite?&&z>=0};total=ws.sum;next if total<=0
  inmem=es.map{|e|e<512 && (bits.getbyte(e/8)&(1<<(e%8)))!=0};fraction=ws.each_with_index.sum{|v,i|inmem[i] ? v : 0.0}/total
  a=R[req];a[:rows]+=1;a[:mass]<<fraction;a[:full]+=1 if inmem.all?;a[:top1]+=1 if inmem[0]
  [1,2,4,6].each{|k|a["top#{k}mass".to_sym]+=ws.first(k).sum/total}
 end
end}
R.each do |req,a|
 a[:mass].sort!;n=a[:rows];q=->(p){a[:mass][[n-1,(n*p).floor].min]}
 puts "request=#{req} rows=#{n} cached_mass_mean=#{(a[:mass].sum/n).round(4)} p10=#{q.call(0.1).round(4)} p50=#{q.call(0.5).round(4)} p90=#{q.call(0.9).round(4)} top1_resident=#{(a[:top1].to_f/n).round(4)} all_routed_resident=#{(a[:full].to_f/n).round(4)} top1_mass=#{(a[:top1mass]/n).round(4)} top2_mass=#{(a[:top2mass]/n).round(4)} top4_mass=#{(a[:top4mass]/n).round(4)} top6_mass=#{(a[:top6mass]/n).round(4)}"
end
