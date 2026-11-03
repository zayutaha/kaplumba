require 'json';require 'zlib'
input=ARGV.fetch(0);dir=ARGV.fetch(1);pred=File.open(File.join(dir,'residual-heldout-predictions.bin'),'rb')
base=Zlib::GzipWriter.open(File.join(dir,'pairs-heldout-residual-baseline.jsonl.gz'))
fit=Zlib::GzipWriter.open(File.join(dir,'pairs-heldout-residual.jsonl.gz'))
count=0;rowid=0
Zlib::GzipReader.open(input){|f|f.each_line do |line|
 x=JSON.parse(line);next unless x['type']=='pair'; ids=x.fetch('rows').map{|r|r.fetch('request_id')}.uniq; next unless ids==[2]
 count+=1;x['number']=count;base.write(JSON.generate(x)+"\n")
 x['rows'].each do |row|
  next unless row['active']; bytes=pred.read(512*4);raise "missing predicted row #{rowid}" unless bytes&&bytes.bytesize==512*4
  floats=bytes.unpack('e*');raise "nonfinite prediction #{rowid}" unless floats.all?(&:finite?)
  row['score_bits']=bytes.unpack('L<*');rowid+=1
 end
 fit.write(JSON.generate(x)+"\n")
end}
raise 'prediction trailing bytes' unless pred.read(1).nil?
base.close;fit.close;pred.close
puts "pairs=#{count} active_rows=#{rowid}"
