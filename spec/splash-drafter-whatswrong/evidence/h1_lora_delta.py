import mlx.core as mx, os, re
R=os.path.expanduser('~/.kaplumba/scratch/draft-ft/ft3/run1/')
W=mx.load(os.path.expanduser('~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2.orig/model.safetensors'))
def load(n): return mx.load(R+f'adapter_{n}.safetensors')
last=load('last'); 
for n in ['step1000','step10000','last']:
    a=load(n); rel=[]; bn=[]; an=[]
    for k in a:
        if not k.endswith('lora_b'): continue
        base=k[:-len('.lora_b')]+'.weight'
        if base not in W: continue
        B=a[k]; A=a[k[:-len('lora_b')]+'lora_a']
        D=2.0*(B@A); rel.append(float(mx.linalg.norm(D))/float(mx.linalg.norm(W[base].astype(mx.float32))))
        bn.append(float(mx.linalg.norm(B)))
    print(n, 'modules',len(rel),'mean |dW|/|W| %.4f'%(sum(rel)/len(rel)),'max %.4f'%max(rel),'min %.4f'%min(rel),'mean|B| %.4f'%(sum(bn)/len(bn)))
# B drift between checkpoints: is it still moving at the end?
for n in ['step1000','step10000']:
    a=load(n); num=den=0.0
    for k in last:
        if k.endswith('lora_b'):
            num+=float(mx.sum((last[k]-a[k])**2)); den+=float(mx.sum(last[k]**2))
    print('||B_last-B_%s|| / ||B_last|| = %.3f'%(n,(num/den)**0.5))
print('keys by type', sorted({k.split('.')[-2]+'.'+k.split('.')[-1] for k in last})[:20])
