import json, pathlib, struct, subprocess, tempfile
ROOT = pathlib.Path(__file__).parent
BIN = ROOT/'route_model_lab'
SRC = pathlib.Path('/private/tmp/route_lab/v1/train.bin').read_bytes()

def expect_reject(data, phrase):
    with tempfile.NamedTemporaryFile() as f:
        f.write(data); f.flush()
        p = subprocess.run([str(BIN), f.name, f.name, f.name, 'frequency'], text=True, capture_output=True)
        assert p.returncode != 0 and phrase in p.stderr, (phrase, p.returncode, p.stderr)

# Reader rejects malformed magic/version/header, exact-size mismatch, and bad IDs.
expect_reject(b'RTE1', 'truncated header')
expect_reject(b'NOPE'+SRC[4:], 'bad magic')
bad = bytearray(SRC); struct.pack_into('<I', bad, 4, 2); expect_reject(bad, 'unsupported dataset version')
expect_reject(SRC[:-1], 'dataset length does not match')
bad = bytearray(SRC); struct.pack_into('<I', bad, 32, 0xffffffff); expect_reject(bad, 'token ID outside vocabulary')
bad = bytearray(SRC); struct.pack_into('<H', bad, 36, 48); expect_reject(bad, 'block ID outside dimensions')
bad = bytearray(SRC); struct.pack_into('<H', bad, 66, struct.unpack_from('<H', bad, 64)[0]); expect_reject(bad, 'duplicate label')
bad = bytearray(SRC); struct.pack_into('<H', bad, 52, 512); expect_reject(bad, 'previous route ID')
# CLI rejects unsafe rank before entering training.
with tempfile.NamedTemporaryFile() as f:
    f.write(SRC); f.flush()
    p = subprocess.run([str(BIN), f.name, f.name, f.name, 'lowrank', '1', '129'], text=True, capture_output=True)
    assert p.returncode != 0 and 'rank must be in 1..128' in p.stderr, p.stderr

base = dict(schema=1, sample_id='a', session_id='s1', group_id='g1', target_token_id=4,
            block=1, labels=list(range(10)), previous_routes=[dict(block=0, experts=list(range(10)))],
            family='chat', turn_index=0)
def export(rows):
    with tempfile.TemporaryDirectory() as td:
        inp=pathlib.Path(td)/'in.jsonl'; out=pathlib.Path(td)/'out'
        inp.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        return subprocess.run(['ruby', str(ROOT/'export_route_dataset.rb'), str(inp), str(out)], text=True, capture_output=True)
for changed, phrase in [
    ({'target_token_id':-1}, 'target_token_id outside uint32'),
    ({'block':48}, 'block outside 0..47'),
    ({'labels':[0]*10}, '10 unique expert IDs'),
    ({'labels':[0,1,2,3,4,5,6,7,8,512]}, '10 unique expert IDs'),
    ({'previous_routes':[dict(block=1, experts=list(range(10)))]}, 'previous route block outside'),
    ({'previous_routes':[dict(block=0, experts=[0,1,2,3,4,5,6,7,8,512])]}, 'previous route must contain'),
]:
    x=base.copy(); x.update(changed); p=export([x]); assert p.returncode != 0 and phrase in p.stderr, (phrase,p.stderr)
x=base.copy(); y=base.copy(); y['sample_id']='b'; y['session_id']='s2'; y['group_id']='g1'
p=export([x,y]); assert p.returncode != 0 and 'group_id leaks' in p.stderr, p.stderr
print('8 reader/CLI checks and 7 exporter provenance/shape checks passed')
