SZ=[2176000,1510400,1971200,1971200,1971200,1971200,1971200,2176000,1510400,1971200,1510400,1971200,1715200,1510400,2176000,1971200,2176000,2329600,2176000,1971200,1715200,1868800,2176000,1971200,1971200,2329600,1971200,2329600,2329600,2329600,1715200,2176000,1971200,2176000,1971200,2329600,1510400,2176000,2176000,1971200,2329600,2176000,2176000,2176000,2329600,2329600,2176000,2662400]
OPT=[108,114,105,71,89,99,108,99,79,73,77,83,110,89,88,64,69,88,115,88,97,90,121,72,84,70,76,80,93,87,80,58,65,84,101,86,87,99,143,58,59,79,105,68,83,86,77,83]
def load(f) rows=File.readlines(f)[1..].map{|l| l.split.map(&:to_i)}; c={}; rows.each{|r| c[r[0]]=(0...48).map{|l| [r[1+2*l],r[2+2*l]]}}; c end
A=load(ARGV[0]); B=ARGV[1] ? load(ARGV[1]) : nil
caps=A.keys.sort
budget=OPT.zip(SZ).sum{|s,b| s*b}+ENV.fetch("EXTRA","0").to_i
def ev(c,tab,idx) tab.each_with_index.sum{|s,l| k=[[s.round/2*2,30].max,220].min; c[k][l][idx]} end
# greedy by marginal tune hits per byte, start at 30
FL=ENV.fetch("FLOOR","30").to_i; alloc=[FL]*48; used=alloc.zip(SZ).sum{|s,b| s*b}
loop do
  best=nil;bv=0
  48.times{|l| nx=alloc[l]+2; next if nx>220; cost=2*SZ[l]; next if used+cost>budget
    g=(A[nx][l][0]-A[alloc[l]][l][0]).to_f/cost; (best=l;bv=g) if g>bv }
  break unless best; alloc[best]+=2; used+=2*SZ[best]
end
tot=->(c,i){ (c[220]||c[caps.last]).sum{|x| 0}; }
puts "budget MiB=%.1f used=%.1f slots opt=%d knap=%d" % [budget/2.0**20, used/2.0**20, OPT.sum, alloc.sum]
acc=ARGV[2].to_f; acc2=ARGV[3].to_f
puts "trace A test-half hits: opt=%d knap=%d  gain=%.3f%%" % [ev(A,OPT,1), ev(A,alloc,1), 100.0*(ev(A,alloc,1)-ev(A,OPT,1))/acc]
puts "trace A test-half hit rate: opt=%.4f knap=%.4f" % [ev(A,OPT,1)/acc, ev(A,alloc,1)/acc] if acc>0
if B then puts "trace B full hits: opt=%d knap=%d hit rate opt=%.4f knap=%.4f" % [ev(B,OPT,0)+ev(B,OPT,1), ev(B,alloc,0)+ev(B,alloc,1), (ev(B,OPT,0)+ev(B,OPT,1))/acc2, (ev(B,alloc,0)+ev(B,alloc,1))/acc2] end
puts alloc.join(",")
