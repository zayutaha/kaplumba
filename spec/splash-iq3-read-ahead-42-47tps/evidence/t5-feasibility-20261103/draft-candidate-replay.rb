require 'json'
require 'zlib'
by=Hash.new{|h,k|h[k]=[]}
Zlib::GzipReader.open(ARGV.fetch(0)){|f|f.each_line{|line|x=JSON.parse(line);by[x['request']]<<x if x['type']=='cycle' && %w[1 2].include?(x['request'])}}
by.each do |request,cycles|
 tokens=cycles.flat_map{|x|x['output']};offset=0; totals=Hash.new(0)
 cycles.each do |x|
  [[1,:top1],[2,:top2],[4,:top4],[8,:top8],[16,:top16]].each do |k,name|
   n=1
   7.times do |i|
    break if offset+1+i>=tokens.length
    break unless x['candidates'].slice(16*i,k).include?(tokens[offset+1+i])
    n+=1
   end
   totals[name]+=n
  end
  totals[:actual]+=x['output'].length;totals[:cycles]+=1;offset+=x['output'].length
 end
 failures=Hash.new(0)
 cycles.each_cons(2) do |a,b|
  next unless a['retained']<a['verified'] && b['cycle']==a['cycle']+1 && a['retained']>=1
  pos=a['retained']-1;next if pos>=7 || b['output'].empty?
  raise 'proposal prefix mismatch' unless a['output'][1..-1]==a['proposals'].first(pos)
  answer=b['output'][0];raise 'invalid correction' unless b['input'][0]==answer && a['proposals'][pos]!=answer
  candidates=a['candidates'].slice(pos*16,16);failures[:rejections]+=1
  [1,2,4,8,16].each{|k|failures["first_#{k}"]+=1 if candidates.first(k).include?(answer)}
 end
 puts "request=#{request} totals=#{totals} failures=#{failures}"
end
