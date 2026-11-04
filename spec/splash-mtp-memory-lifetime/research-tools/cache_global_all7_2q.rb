require 'json'
map={};File.foreach('/private/tmp/qfn-mtp-slot-trace.jsonl'){|l|e=JSON.parse(l);(e['blocks']||[]).each{|b|map[b]=e['pool']} if e['kind']=='pool_init'}
sizes=[2176055,1510400,1971238,1715200,2585609,2124800,2662400];native=[2176000,1510400,1971200,1715200,2585600,1868800,2662400];reserve=0;budgets=[3_500_000_000,4_500_000_000,5_000_000_000,5_500_000_000,5_800_000_000]; fractions=[0.25,0.5,0.75];settings=budgets.product(fractions).to_h{|b,f|["2q_#{b}_#{f}",{budget:b-reserve,limit:((b-reserve)*f).to_i,prob:{},prot:{},used:0,protected:0,hits:0,missbytes:0}]}
ARGV.each do |path|
 states=Marshal.load(Marshal.dump(settings)); n=0
 File.foreach(path) do |line|
  e=JSON.parse(line);next unless e['type']=='routes' && e['row_contexts'].any?{|c|c[0].to_s=='1'};block=e['block'];pool=map[block];next if pool.nil?;phase=e['phase'];ids=e['tiles'].map(&:first).select{|x|x<512}.uniq
  ids.each do |id|
   key=[pool,block,id];n+=1 if phase=='decode';size=sizes[pool]
   states.each_value do |s|
    if (b=s[:prot].delete(key));s[:hits]+=1 if phase=='decode';s[:prot][key]=b
    elsif (b=s[:prob].delete(key));if phase=='decode';s[:hits]+=1;s[:prot][key]=b;s[:protected]+=b;else;s[:prob][key]=b;end
    else;s[:missbytes]+=native[pool] if phase=='decode';s[:prob][key]=size;s[:used]+=size
    end
    while s[:protected]>s[:limit] && !s[:prot].empty?;k,b=s[:prot].shift;s[:protected]-=b;s[:prob][k]=b;end
    while s[:used]>s[:budget];k,b=s[:prob].shift;if !k;k,b=s[:prot].shift;s[:protected]-=b;end;raise 'empty' unless k;s[:used]-=b;end
   end
  end
 end
 puts "#{File.basename(path)} accesses=#{n}";states.each{|name,s|puts "#{name} hits=#{s[:hits]} miss_bytes=#{s[:missbytes]}"}
end
