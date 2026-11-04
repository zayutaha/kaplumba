require 'json'
map={};File.foreach('/private/tmp/qfn-mtp-slot-trace.jsonl'){|l|e=JSON.parse(l);(e['blocks']||[]).each{|b|map[b]=e['pool']} if e['kind']=='pool_init'}
tables={'original'=>[641,320,686,320,412,512,512],'fit_6.5gb'=>[437,320,597,320,343,512,512]}
ARGV.each do |path|
 lrus=tables.transform_values{Array.new(7){[]}};hits=Hash.new(0);counts=Hash.new(0); mismatches=0; n=0; pref=0
 File.foreach(path) do |line|
  e=JSON.parse(line);next unless e['type']=='routes' && e['row_contexts'].any?{|c|c[0].to_s=='1'}
  block=e['block'];pool=map[block];next if pool.nil? || pool>=5
  context=e['row_contexts'];phase=e['phase'];pref+=1 if phase=='prefill'
  ids=e['tiles'].map(&:first).select{|x|x<512}.uniq
  if phase=='decode'
    selected=[];context.each_with_index{|ctx,i|next unless ctx[0].to_s=='1' && i%8 < e['verify_rows'][ctx[2]]; selected.concat(e['selected'][i*(e['top_k']+e['shared_slices']),e['top_k']])};mismatches+=1 if ids.sort != selected.uniq.sort
  end
  ids.each do |id|
    key=[block,id];n+=1 if phase=='decode';tables.each do |name,caps|
      a=lrus[name][pool];i=a.index(key);hits[name]+=1 if phase=='decode' && i
      a.delete_at(i) if i;a.shift if a.size>=caps[pool];a<<key
    end
  end
 end
 puts "#{File.basename(path)} decode_accesses=#{n} prefill_records=#{pref} tile_mismatches=#{mismatches}"
 tables.each_key{|t|puts "#{t} hits=#{hits[t]}/#{n} rate=#{(100.0*hits[t]/n).round(2)}%"}
end
