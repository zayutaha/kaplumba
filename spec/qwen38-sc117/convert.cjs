const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path')
const root=process.env.HOME+'/.kaplumba/models', source=root+'/incoai/Qwen3.8-Flash-Next-DFlash2'
const ref=source+'/model.safetensors', buf=Buffer.alloc(20000)
fs.readSync(fs.openSync(ref,'r'),buf)
const metadata=JSON.parse(buf.subarray(8,8+Number(buf.readBigUInt64LE())))
function map(k){
 const [,i,name]=k.match(/^layers\.(\d+)\.(.*)$/)||[,,k]
 const key={
  'candidate_selector.hidden_projection.weight':'selector_hidden.weight',
  'candidate_selector.predecessor_codebook':'selector_predecessor.weight',
  'candidate_selector.successor_codebook':'selector_successor.weight',
  'norm.weight':'output_norm.weight','hidden_norm.weight':'enc.output_norm.weight','fc.weight':'fc.weight',
  'attention_conv.base_kernel':'attn_conv_base','attention_conv.kernel_projection.weight':'attn_conv_proj.weight',
  'mlp_conv.base_kernel':'ffn_conv_base','mlp_conv.kernel_projection.weight':'ffn_conv_proj.weight',
  'input_layernorm.weight':'attn_norm.weight','post_attention_layernorm.weight':'ffn_norm.weight'
 }[name]||name.replace('self_attn.','attn_').replace('mlp.','ffn_').replace('o_proj.','output.').replace('_proj.','.')
 return i==null?key:'blk.'+i+'.'+key
}
const rows=Object.entries(metadata).filter(([k])=>k!=='__metadata__').map(([k,v])=>{
 if(v.dtype!=='BF16')throw Error(k)
 return [map(k),...v.data_offsets].join(' ')
})
const file=process.argv[2], dir=path.resolve(file+'.splash')
fs.mkdirSync(dir,{recursive:true})
cp.execFileSync(process.argv[3],[file,ref,dir+'/model.tmp'],{input:rows.join('\n'),stdio:['pipe','inherit','inherit']})
fs.renameSync(dir+'/model.tmp',dir+'/model.safetensors')
fs.copyFileSync(source+'/config.json',dir+'/config.json')
console.log(dir,rows.length)
