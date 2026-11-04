require 'json'
map={};File.foreach('/private/tmp/qfn-mtp-slot-trace.jsonl'){|l|e=JSON.parse(l);(e['blocks']||[]).each{|b|map[b]=e['pool']} if e['kind']=='pool_init'}
sizes=[2176055,1510400,1971238,1715200,2585609,2124800,2662400];reserve=0; budgets=[2_300_000_000,4_500_000_000,5_500_000_000,6_500_000_000,7_000_000_000,7_295_631_360].to_h{|n|["global_all_#{n}",n]}; tables={'static_original'=>[641,320,686,320,412,512,512],'static_fitted_6.5GB'=>[437,320,597,320,343,512,512]}
native=[2176000,1510400,1971200,1715200,2585600,1868800,2662400];
ARGV.each do |path|
 static=tables.transform_values{Array.new(7){[]}};globals=budgets.transform_values{{}};used=budgets.transform_values{0};hits=Hash.new(0);miss_bytes=Hash.new(0);n=0;peak=Hash.new(0)
 File.foreach(path) do |line|
  e=JSON.parse(line);next unless e['type']=='routes' && e['row_contexts'].any?{|c|c[0].to_s=='1'};block=e['block'];pool=map[block];next if pool.nil?;phase=e['phase'];ids=e['tiles'].map(&:first).select{|x|x<512}.uniq
  ids.each do |id|
   key=[pool,block,id];n+=1 if phase=='decode'
   tables.each{|name,caps|if pool>=5;hits[name]+=1 if phase=='decode';next;end;a=static[name][pool];i=a.index(key);hits[name]+=1 if phase=='decode'&&i;miss_bytes[name]+=native[pool] if phase=='decode'&&!i;a.delete_at(i) if i;a.shift if a.size>=caps[pool];a<<key}
   budgets.each do |name,budget|
    cache=globals[name];found=cache.delete(key);if found;hits[name]+=1 if phase=='decode';else;miss_bytes[name]+=native[pool] if phase=='decode';while used[name]+sizes[pool]>budget;old,bytes=cache.shift;raise 'empty' unless old;used[name]-=bytes;end;used[name]+=sizes[pool];end;cache[key]=sizes[pool];peak[name]=[peak[name],used[name]].max
   end
  end
 end
 puts "#{File.basename(path)} accesses=#{n} reserve=#{reserve}"
 (tables.keys+budgets.keys).each{|name|puts "#{name} hits=#{hits[name]}/#{n} rate=#{(100.0*hits[name]/n).round(2)}% logical_miss_bytes=#{miss_bytes[name]}"}
end
