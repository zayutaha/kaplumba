require 'json'
require 'zlib'
cycles=Hash.new{|h,k|h[k]=[]}
Zlib::GzipReader.open(ARGV.fetch(0)){|f|f.each_line{|line|x=JSON.parse(line);cycles[x['request']]<<x if x['type']=='cycle' && %w[1 2].include?(x['request'])}}
cycles.each do |request, rows|
  prompt=rows.first.fetch('history_before_first_cycle')
  outputs=rows.flat_map{|x|x.fetch('output')}; all=prompt+outputs
  [2,3,4,6,8].each do |n|
    index=Hash.new{|h,k|h[k]=[]}
    (0..all.length-n).each{|i|index[all[i,n]]<<i}
    offset=0; anchors=0; matches=0; hits=0; extra=0
    rows.each do |row|
      anchor=prompt.length+offset; offset+=row['output'].length
      next if anchor<n-1 || anchor+1>=all.length
      anchors+=1; key=all[(anchor-n+1),n]
      # Entire candidate continuation must come from tokens observed at this anchor.
      prev=index[key].reverse.find{|start| start+n<=anchor}
      next unless prev
      hits+=1; proposed=0
      7.times do |j|
        break if prev+n+j>anchor || anchor+1+j>=all.length
        proposed+=1
        break if all[prev+n+j]!=all[anchor+1+j]
        matches+=1; extra+=1
      end
    end
    puts "request=#{request} context=#{n} anchors=#{anchors} found=#{hits} matching_draft_tokens=#{matches} oracle_mean_output=#{(1.0+extra.to_f/anchors).round(3)}"
  end
end
