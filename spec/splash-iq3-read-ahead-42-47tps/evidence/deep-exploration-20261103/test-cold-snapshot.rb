require 'json';require 'tmpdir';require 'fileutils'
require ENV.fetch('COLD_REPLAY',File.join(__dir__,'cold-byte-full-snapshot.rb'))
bits=->(f){[f].pack('e').unpack1('L<')}
pair={'type'=>'pair','schema'=>1,'number'=>1,'producer_block'=>0,'demand_block'=>1,'feature_timestamp_ns'=>30,'demand_timestamp_ns'=>49,'experts'=>16,'top_k'=>2,'rows'=>[{'request_id'=>2,'cycle'=>0,'lane'=>0,'logical_position'=>1,'active'=>true,'score_bits'=>([0,5,-100]+Array.new(13,0)).map{|v|bits.call(v.to_f)},'labels'=>[1,2]}]}
events=[
 {'kind'=>'pool_init','timestamp_ns'=>1,'pool'=>0,'blocks'=>[1]},
 {'kind'=>'slot_published','timestamp_ns'=>20,'block'=>1,'pool'=>0,'expert'=>2},
 {'kind'=>'slot_claim','timestamp_ns'=>40,'block'=>1,'pool'=>0,'expert'=>3,'evicted_block'=>1,'evicted_expert'=>2},
 {'kind'=>'route_begin','timestamp_ns'=>49,'route'=>1,'phase'=>'decode','block'=>1,'request'=>2,'cycle'=>0},
 {'kind'=>'route_miss','timestamp_ns'=>50,'route'=>1,'block'=>1,'pool'=>0,'expert'=>1,'request'=>2,'cycle'=>0},
 {'kind'=>'route_miss','timestamp_ns'=>51,'route'=>1,'block'=>1,'pool'=>0,'expert'=>2,'request'=>2,'cycle'=>0}
]
Dir.mktmpdir('cold-snapshot-') do |d|
 pair_path=File.join(d,'pairs');slot_path=File.join(d,'slots')
 File.write(pair_path,JSON.generate(pair)+"\n")
 slot=[{'type'=>'begin','version'=>1}]+events.each_with_index.map{|e,i|e.merge('type'=>'event','sequence'=>i)}+[{'type'=>'end','events'=>events.size,'truncated'=>false}]
 File.write(slot_path,slot.map{|x|JSON.generate(x)}.join("\n")+"\n")
 result=IQ3ColdByteTransfer.evaluate(pair_path,slot_path,top_ks:[1])['top_k']['1']
 raise "expected one actionable miss, got #{result[:actionable_miss_keys]}" unless result[:actionable_miss_keys]==1
 raise "expected matching recall 1.0, got #{result['byte_recall']}" unless result['byte_recall']==1.0
 raise "expected 2176000 candidate bytes, got #{result[:proposed_cold_bytes]}" unless result[:proposed_cold_bytes]==2176000
 puts 'feature-time resident noncandidate correctly excluded'
end
