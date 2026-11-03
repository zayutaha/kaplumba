require 'json';require 'zlib'
by=Hash.new{|h,k|h[k]=[]}
Zlib::GzipReader.open(ARGV.fetch(0)){|g|g.each_line{|line|x=JSON.parse(line);by[x['request']]<<x if x['type']=='cycle'&&%w[1 2].include?(x['request'])}}
all={};offsets={}
by.each{|req,rows|all[req]=rows.flat_map{|x|x['output']};o=0;offsets[req]=rows.map{|x|i=o;o+=x['output'].size;i}}
counts=Array.new(7){Array.new(17,0)}
by['1'].each_with_index do |row,i|
 next if row['cycle']>=400;off=offsets['1'][i]
 7.times do |j|
  truth=all['1'][off+j+1];next if truth.nil?
  rank=row['candidates'].slice(j*16,16).index(truth)||16;counts[j][rank]+=1
 end
end
probs=counts.map{|v|tot=v.sum+17*0.5;v.map{|n|(n+0.5)/tot}}
puts 'training_rank_recall_at4='+counts.map{|v|((v.first(4).sum.to_f/v.sum)*100).round(1)}.inspect
budgets=[8,16,32,64]
[['request1_development','1'],['request2_heldout','2']].each do |name,req|
 rows=by.fetch(req);sum=Hash.new(0);used=0
 rows.each_with_index do |row,i|
  next if req=='1' && row['cycle']<400
  off=offsets[req][i];next if off+7>=all[req].size
  lists=7.times.map{|j|row['candidates'].slice(j*16,16)};next unless lists.all?{|a|a&&a.size==16&&a.uniq.size==16}
  used+=1;sum[:actual]+=row['output'].size
  n=1;7.times{|j|break unless row['proposals'][j]==all[req][off+1+j];n+=1};sum[:single_path_8]+=n
  frontier=[];16.times{|r|frontier<<[probs[0][r],0,[r]]}
  tree={};max=budgets.max
  (max-1).times do |step|
   ix=(0...frontier.size).max_by{|i2|frontier[i2][0]};item=frontier.delete_at(ix);break unless item
   probability,depth,path=item;tree[path]=true
   if depth<6;16.times{|r|frontier<<[probability*probs[depth+1][r],depth+1,path+[r]]};end
   count=step+2
   next unless budgets.include?(count)
   matched=1;path=[]
   7.times do |j|
    rank=lists[j].index(all[req][off+1+j]);break unless rank
    path=path+[rank];break unless tree[path];matched+=1
   end
   sum["tree#{count}".to_sym]+=matched
  end
 end
 puts "#{name} anchors=#{used} "+sum.map{|k,v|"#{k}=#{(v.to_f/used).round(3)}"}.join(' ')
end
