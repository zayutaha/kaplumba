head=File.read(File.join(__dir__, 'oracle-expert-cache.rb')).split("pools={};").first
eval(head,TOPLEVEL_BINDING)
def candidate(seq,cap)
 n=seq.size;future={};nextpos=Array.new(n)
 (n-1).downto(0){|i|k=seq[i];nextpos[i]=future.fetch(k,n+1);future[k]=i}
 resident={};h=Heap.new;miss=0
 seq.each_with_index do |k,i|
  unless resident.key?(k)
   if resident.size>=cap
    loop do
     x=h.pop;raise 'empty' unless x
     if resident[x[1]]==x[0];resident.delete(x[1]);break;end
    end
    miss+=1
   end
  end
  resident[k]=nextpos[i];h.push([nextpos[i],k])
 end
 miss
end
def exact(seq,cap)
 states=seq.uniq.combination([cap,seq.uniq.size].min).to_h{|a|[a.sort,0]}
 seq.each do |k|
  nxt={}
  states.each do |cache,cost|
   if cache.include?(k);old=nxt[cache];nxt[cache]=[old || cost,cost].min
   else
    cache.each{|victim|newcache=(cache-[victim]+[k]).sort;old=nxt[newcache];nxt[newcache]=[old || cost+1,cost+1].min}
   end
  end
  states=nxt
 end
 states.values.min || 0
end
count=0
(1..7).each{|n|[0,1,2].repeated_permutation(n){|seq|(1..3).each{|cap|a=candidate(seq,cap);b=exact(seq,cap);raise "seq=#{seq} cap=#{cap} candidate=#{a} exact=#{b}" unless a==b;count+=1}}}
puts "checked=#{count}, all match brute force"
