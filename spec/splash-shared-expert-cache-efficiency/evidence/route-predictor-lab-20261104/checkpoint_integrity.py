import pathlib, shutil, struct, subprocess, tempfile
root=pathlib.Path(__file__).parent
binary=root/'route_model_lab'
ckpt=root/'lowrank-r16-seed1.lrkc'
data=root/'v2rebuild/validation.bin'
base=ckpt.read_bytes()
def reject(blob, expected):
    with tempfile.NamedTemporaryFile() as f:
        f.write(blob); f.flush()
        p=subprocess.run([str(binary),'--bench-checkpoint',f.name,str(data),'1'],capture_output=True,text=True)
        assert p.returncode != 0 and expected in p.stderr, (expected,p.returncode,p.stderr)
reject(base[:20], 'truncated lowrank checkpoint')
b=bytearray(base); b[0]=ord('X'); reject(b,'bad lowrank checkpoint magic')
b=bytearray(base); struct.pack_into('<I',b,4,2); reject(b,'unsupported lowrank checkpoint version')
b=bytearray(base); struct.pack_into('<I',b,28,15); reject(b,'invalid lowrank checkpoint parameter dimensions')
reject(base+b'X','lowrank checkpoint length mismatch')
b=bytearray(base); b[56] ^= 1; reject(b,'lowrank checkpoint checksum mismatch')
# Checkpoint architecture mismatch is rejected before scoring.
b=bytearray(base); struct.pack_into('<I',b,8,struct.unpack_from('<I',b,8)[0]+1)
with tempfile.NamedTemporaryFile() as f:
    f.write(b); f.flush()
    p=subprocess.run([str(binary),'--bench-checkpoint',f.name,str(data),'1'],capture_output=True,text=True)
    assert p.returncode != 0 and 'dataset dimensions mismatch' in p.stderr, p.stderr
print('7 checkpoint integrity/compatibility rejection cases passed')
