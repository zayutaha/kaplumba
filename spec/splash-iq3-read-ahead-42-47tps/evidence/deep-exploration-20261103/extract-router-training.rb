require 'json';require 'zlib';require 'fileutils'
out=ARGV.fetch(1);raise 'output exists' if File.exist?(out);Dir.mkdir(out);handles={};counts=Hash.new(0);heldout_id=0
Zlib::GzipReader.open(ARGV.fetch(0)){|f|f.each_line do |line|
 x=JSON.parse(line);next unless x['type']=='pair';block=x.fetch('demand_block');raise 'bad block' unless (1..47).include?(block)
 x.fetch('rows').each do |row|
  next unless row['active'];request=row.fetch('request_id');next unless [1,2].include?(request)
  bits=row.fetch('score_bits');labels=row.fetch('labels');raise 'bad geometry' unless bits.size==512&&labels.size==10&&labels.all?{|e|e.between?(0,511)}
  path=File.join(out,"#{request}-#{format('%02d',block)}.bin");io=(handles[path]||=File.open(path,'wb'))
  id=request==2 ? (heldout_id+=1)-1 : 0
  io.write([id,row.fetch('cycle')].pack('L<L<'));io.write(bits.pack('L<*'));io.write(labels.pack('v*'));counts[[request,block]]+=1
 end
end}
handles.each_value(&:close)
puts "heldout_rows=#{heldout_id} train_rows=#{counts.select{|k,v|k[0]==1}.values.sum} test_rows=#{counts.select{|k,v|k[0]==2}.values.sum} heads=#{counts.keys.map(&:last).uniq.size}"
