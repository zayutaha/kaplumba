#!/usr/bin/env ruby
require 'json'
require 'fileutils'
require 'set'
MAGIC='RTE1'; VERSION=1; TOP_K=10; PREV_K=10; BLOCKS=48; EXPERTS=512
usage = 'usage: export_official_splits.rb TRAIN.jsonl VALID.jsonl TEST.jsonl OUTPUT_DIR'
abort usage unless ARGV.length == 4
paths = ARGV[0,3]
out = ARGV[3]
expected = %w[training validation test]
seen_groups = {}; seen_sessions = {}; seen_ids = Set.new; max_token = -1
FileUtils.mkdir_p(out)
paths.each_with_index do |path, split_i|
  split = expected[split_i]
  temp = File.join(out, "#{split}.bin.tmp")
  count = 0
  File.open(temp, 'wb') do |io|
    io.write(MAGIC); io.write([VERSION, 0, 1, BLOCKS, EXPERTS, TOP_K, PREV_K].pack('V7'))
    File.foreach(path).with_index do |line, i|
      r=JSON.parse(line); where="#{split} row #{i+1}"
      raise "#{where}: split mismatch" unless r.fetch('split') == split
      sid=r.fetch('session_id'); gid=r.fetch('group_id'); id=r.fetch('sample_id')
      raise "#{where}: invalid identity" unless [sid,gid,id].all?{|v|v.is_a?(String)&&!v.empty?}
      raise "#{where}: duplicate sample id across splits" unless seen_ids.add?(id)
      raise "#{where}: session/group mapping changed" if seen_sessions.key?(sid) && seen_sessions[sid] != gid
      seen_sessions[sid]=gid
      raise "group_id leaks across splits: #{gid}" if seen_groups.key?(gid) && seen_groups[gid] != split
      seen_groups[gid]=split
      token=r.fetch('target_token_id'); block=r.fetch('block'); labels=r.fetch('labels')
      raise "#{where}: token outside uint32" unless token.is_a?(Integer)&&(0..0xffff_ffff).cover?(token)
      raise "#{where}: block outside 0..47" unless block.is_a?(Integer)&&(0...BLOCKS).cover?(block)
      raise "#{where}: invalid/duplicate labels" unless labels.is_a?(Array)&&labels.length==TOP_K&&labels.all?{|e|e.is_a?(Integer)&&(0...EXPERTS).cover?(e)}&&labels.uniq.length==TOP_K
      hist=r.fetch('previous_routes',[])
      raise "#{where}: previous_routes not array" unless hist.is_a?(Array)
      blocks=[]
      hist.each do |p|
        b=p.fetch('block'); es=p.fetch('experts')
        raise "#{where}: noncausal/invalid previous route block" unless b.is_a?(Integer)&&(0...block).cover?(b)
        raise "#{where}: invalid/duplicate previous route IDs" unless es.is_a?(Array)&&es.length==TOP_K&&es.all?{|e|e.is_a?(Integer)&&(0...EXPERTS).cover?(e)}&&es.uniq.length==TOP_K
        blocks << b
      end
      raise "#{where}: duplicate previous-route block" unless blocks.uniq.length==blocks.length
      prev=hist.find{|p|p['block']==block-1}; pe=prev ? prev.fetch('experts') : []
      family={'chat'=>0,'coding'=>1,'explanation'=>2}.fetch(r['family'],3)
      turn=r.fetch('turn_index',0); raise "#{where}: turn exceeds uint8" unless (0..255).cover?(turn)
      status={'anchor'=>0,'accepted'=>1,'rejected'=>2,'verified_unused'=>3}.fetch(r.fetch('proposal_status'),255)
      io.write([token,block,turn,family,(prev ? 1 : 0),status,0,0].pack('VvCCCCCC'))
      io.write((pe+[0xffff]*(PREV_K-pe.length)).pack('v*')); io.write(labels.pack('v*'))
      count+=1; max_token=[max_token,token].max
    end
    io.seek(8); io.write([count].pack('V'))
  end
  File.rename(temp,File.join(out,"#{split}.bin"))
  puts "#{split}=#{count}"
end
paths.each_with_index do |_path, i|
  split=expected[i]; File.open(File.join(out, "#{split}.bin"), 'r+b'){|io|io.seek(12);io.write([max_token+1].pack('V'))}
end
meta={'train'=>File.size(File.join(out,'training.bin')),'validation'=>File.size(File.join(out,'validation.bin')),'test'=>File.size(File.join(out,'test.bin')),'vocab'=>max_token+1,'groups'=>seen_groups.size,'sessions'=>seen_sessions.size,'group_split_counts'=>seen_groups.values.each_with_object(Hash.new(0)){|v,h|h[v]+=1}}
File.write(File.join(out,'meta.json'),JSON.pretty_generate(meta)+"\n")
puts JSON.generate(meta)
