require 'zlib'

def read_exact(f,n)
 s=f.read(n); raise "truncated #{n}" unless s && s.bytesize==n; s
end
def u32(f); read_exact(f,4).unpack1('V'); end
def u64(f); read_exact(f,8).unpack1('Q<'); end
def str(f); n=u64(f); raise 'oversize' if n>100_000_000; read_exact(f,n); end
def skip(f,t)
 sizes={0=>1,1=>1,2=>2,3=>2,4=>4,5=>4,6=>4,7=>1,10=>8,11=>8,12=>8}
 if sizes[t]; f.seek(sizes[t],IO::SEEK_CUR)
 elsif t==8; f.seek(u64(f),IO::SEEK_CUR)
 elsif t==9
  inner=u32(f); n=u64(f); raise 'oversize array' if n>100_000_000
  if sizes[inner];f.seek(sizes[inner]*n,IO::SEEK_CUR);else;n.times{skip(f,inner)};end
 else; raise "unknown type #{t}"
 end
end
File.open(ARGV[0],'rb') do |f|
 raise 'not GGUF' unless read_exact(f,4)=='GGUF'
 ver=u32(f); nt=u64(f); nk=u64(f); align=32
 nk.times do
  key=str(f); type=u32(f)
  if key=='general.alignment' && type==4;align=u32(f);else;skip(f,type);end
 end
 tensors=nt.times.map do
  name=str(f); nd=u32(f);raise 'bad ndim' if nd>4; dims=nd.times.map{u64(f)};type=u32(f);off=u64(f)
  {name:name,dims:dims,type:type,offset:off}
 end
 data_start=(f.pos+align-1)/align*align
 puts "version=#{ver} tensors=#{nt} data_start=#{data_start}"
 tensors.select{|t| t[:name].include?('exps') && t[:dims].size>=3 && t[:dims][-1]==512}.first(8).each do |t|
  # Derive byte stride from the next tensor; exclude end padding by selecting
  # 128 KiB at each expert start. GGUF 32-byte alignment is negligible here.
  nxt=tensors.select{|x|x[:offset]>t[:offset]}.min_by{|x|x[:offset]}; next unless nxt
  raw=nxt[:offset]-t[:offset];next unless raw%512==0
  stride=raw/512;next if stride<131072
  blocks=[0,1,2,17,127].map{|i|f.seek(data_start+t[:offset]+i*stride);read_exact(f,131072)}
  base=blocks[0]; base_z=Zlib::Deflate.deflate(base,1).bytesize
  planes=Array.new(8){"\0".b*(base.bytesize/8)}; counts=Array.new(8,0)
  base.bytes.each_slice(8).with_index do |slice,i|
   8.times do |bit|
    v=0;slice.each_with_index{|b,j|v|=((b>>bit)&1)<<j};planes[bit].setbyte(i,v);counts[bit]+=slice.count{|b|(b&(1<<bit))!=0}
   end
  end
  total=planes.sum{|p|Zlib::Deflate.deflate(p,1).bytesize};puts "#{t[:name]} type=#{t[:type]} raw_zlib=#{(base_z.to_f/base.bytesize).round(4)} bitplane_zlib=#{(total.to_f/base.bytesize).round(4)} one_fractions=#{counts.map{|c|(c.to_f/base.bytesize).round(3)}}"
 end
end
