# Eviction-side next-use predictors (agy r42 turn5 #2,#3,#5) on routes.jsonl. Baseline lrup = LRU + current-batch protection.
# usage: ruby sim38.rb routes.jsonl cap runs   runs: lrup,belady,topic,coact:W,hazard:N,topic+hazard:N ...
require "json"; require "set"
PATH=ARGV[0]; CAP=(ARGV[1]||93).to_i; RUNS=(ARGV[2]||"lrup").split(","); LAYERS=48; NK=LAYERS*512
INVERT=ENV["INVERT"]=="1"
keys=[];layer=[];scored=[];cyc_of=[];rec=[];rec_keys=[];prefill=[]
cyc=0;cycles=0;rc=-1
File.foreach(PATH){|line|
  next unless line.start_with?('{"type":"routes"')
  r=JSON.parse(line); b=r["block"]; dec=r["phase"]=="decode"
  if dec && b==0 then cyc+=1;cycles+=1 end
  rc+=1
  ex=(r["selected"]||[]).select{|e|e.is_a?(Integer)&&e>=0&&e<512}.uniq
  rec_keys<<ex.map{|e|b*512+e}
  ex.each{|e|keys<<b*512+e;layer<<b;scored<<dec;cyc_of<<cyc;rec<<rc;prefill<<!dec}}
HALF=cycles/2; N=keys.size
nxt=Array.new(N);li={};(N-1).downto(0){|i|nxt[i]=li[keys[i]]||N;li[keys[i]]=i}
sim=lambda{|pol,par|
  res=Array.new(LAYERS){{}}; tl=Array.new(LAYERS,0); last=Array.new(NK,nil); freq=Array.new(NK,0)
  topic=Array.new(NK,false)       # routed during any prefill so far
  co=Array.new(NK){nil}           # co[k]: Hash partner->count (same layer, same record)
  hits=[0,0];tot=[0,0];cur=-1;cs=nil
  use_topic=pol.to_s.include?("topic"); use_haz=pol.to_s.include?("hazard"); use_co=pol.to_s.include?("coact")
  keys.each_index{|i|
    k=keys[i];b=layer[i];pl=res[b];t=tl[b];tl[b]+=1
    if rec[i]!=cur
      cur=rec[i];cs=Set.new(rec_keys[cur])
      if use_co then ks=rec_keys[cur]; ks.each{|a| h=(co[a]||=Hash.new(0)); ks.each{|c| h[c]+=1 if c!=a}} end
    end
    topic[k]=true if prefill[i]
    freq[k]+=1
    hit=pl.key?(k)
    if pol==:belady
      if hit then pl[k]=nxt[i] end
    elsif hit then pl.delete(k);pl[k]=true end
    unless hit
      if pl.size>=CAP
        v=case pol
        when :belady then pl.max_by{|x,vv|INVERT ? -vv : vv}[0]
        else
          cand=pl.keys.reject{|x|cs.include?(x)}; cand=pl.keys if cand.empty?
          if use_topic && !INVERT
            far=cand.select{|x|!topic[x]}; cand=far unless far.empty?
          end
          if use_haz
            far=cand.select{|x|t-last[x] > par}
            if INVERT then cand=cand.reject{|x| t-last[x] > par} .then{|c| c.empty? ? cand : c}
            elsif !far.empty? then cand=far; v=cand.min_by{|x|[freq[x],last[x]]}
            end
          end
          if use_co
            # score = sum of co-activation counts with the current batch's experts (low = unlikely to be needed next)
            sc=lambda{|x| h=co[x]; h ? cs.sum{|y|h[y]} : 0}
            v=INVERT ? cand.max_by{|x|[sc.(x),-last[x]]} : cand.min_by{|x|[sc.(x)/(1.0+freq[x]),last[x]]} if par.to_i!=0 || true
          end
          v||=cand.first
        end
        pl.delete(v)
      end
      pl[k]=(pol==:belady ? nxt[i] : true)
    end
    last[k]=t
    next unless scored[i]
    h=cyc_of[i]>HALF ? 1:0; tot[h]+=1; hits[h]+=1 if hit}
  [hits[0].to_f/tot[0],hits[1].to_f/tot[1],tot[1]-hits[1]]}
$stderr.puts "records=#{rc+1} N=#{N} cycles=#{cycles}"
RUNS.each{|s| n,p=s.split(":"); pol=n.to_sym; par=(p||0).to_f; t0=Time.now
  a,b,m=sim.(pol,par); puts format("%s%s\t%s\ttune %.4f held %.4f miss %d",INVERT ? "INV-":"",n,p||"-",a,b,m); $stderr.puts "#{s} #{(Time.now-t0).round}s"}
