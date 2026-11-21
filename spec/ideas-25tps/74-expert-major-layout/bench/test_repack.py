#!/usr/bin/env python3
"""Spec 74 T2 tests: synthetic files only.  Run: python3 test_repack.py   (REPACK_PATH=<tool.py> to test a copy)"""
import hashlib
import importlib.util
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.environ.get('REPACK_PATH', os.path.join(HERE, 'repack_expert_major.py'))
spec = importlib.util.spec_from_file_location('repack_tool', TOOL)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
PAGE = 16384
E = 8
NB = 3
al = R.al
# odd sizes per (block, tensor); none a page multiple; last block's sizes differ
SIZES = {(0, 0): 5001, (0, 1): 17001, (0, 2): 33003,
         (1, 0): 16385, (1, 1): 4097, (1, 2): 20000,
         (2, 0): 40001, (2, 1): 16383, (2, 2): 9}
PHASES = ['journal_partial', 'journal_renamed', 'state_journaled', 'write_partial', 'written_before_fsync',
          'state_written', 'verified_before_state', 'state_verified', 'idx_written', 'state_done',
          'journal_deleted']


def build(d, start=0, seed=1):
    """tensor-major synthetic packed file: zero padding, file ends unpadded (like the real one)."""
    rnd = random.Random(seed)
    prefix = os.path.join(d, 'experts')
    pos = start
    lines = []
    blob = bytearray(start)
    src = 1000
    proj = {}  # src -> bytes
    for b in range(NB):
        for t in range(3):
            sz = SIZES[(b, t)]
            for e in range(E):
                data = bytes(rnd.getrandbits(8) for _ in range(sz))
                lines.append((src, pos, sz))
                proj[src] = data
                blob += b'\0' * (pos - len(blob))
                blob += data
                pos = al(pos + sz)
                src += 7 + rnd.randrange(50) * 3
    open(prefix + '.bin', 'wb').write(blob)
    open(prefix + '.idx', 'wb').write(R.idx_bytes(lines))
    return prefix, proj


def run_tool(prefix, jdir, mode, hashes, **kw):
    R.Repacker(prefix, mode, hashes, jdir, E, [1, 2, 0], log=lambda *_: None, **kw).run()


def read(path):
    return open(path, 'rb').read()


def projections_via_idx(prefix):
    out = {}
    b = read(prefix + '.bin')
    for src, dst, n in R.load_idx(prefix + '.idx'):
        out[src] = b[dst:dst + n]
    return out


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='s74_', dir=os.environ.get('S74_TMP'))
        self.prefix, self.proj = build(self.d)
        self.hashes = os.path.join(self.d, 'h.txt')
        self.j = os.path.join(self.d, 'jrnl')
        R.hash_all(self.prefix, self.hashes, log=lambda *_: None)
        self.orig_bin = read(self.prefix + '.bin')
        self.orig_idx = read(self.prefix + '.idx')
        R.CRASH = None

    def tearDown(self):
        R.CRASH = None
        shutil.rmtree(self.d, ignore_errors=True)

    def crash_at(self, phase, block, scribble=False):
        def hook(p, b):
            if p == phase and b == block:
                if scribble:
                    blks = R.Plan(R.load_idx(self.prefix + '.idx.tensor-major'), E, [1, 2, 0],
                                  'tensor-major', 'expert-major').blocks[b]
                    fd = os.open(self.prefix + '.bin', os.O_RDWR)
                    cut = blks['start'] + blks['len'] * 6 // 10
                    os.pwrite(fd, b'\xee' * (blks['start'] + blks['len'] - cut), cut)
                    os.close(fd)
                raise R.Crash(p)
        R.CRASH = hook

    def assert_expert_major(self):
        lines = R.load_idx(self.prefix + '.idx')
        for b in range(NB):
            seg = lines[b * 3 * E:(b + 1) * 3 * E]
            for e in range(E):
                gate, up, down = seg[1 * E + e], seg[2 * E + e], seg[0 * E + e]
                self.assertEqual(up[1], gate[1] + al(gate[2]))
                self.assertEqual(down[1], up[1] + al(up[2]))
                self.assertEqual(gate[1] % PAGE, 0)
                if e:
                    prev = seg[0 * E + e - 1]
                    self.assertEqual(gate[1], prev[1] + al(prev[2]))
        self.assertEqual(projections_via_idx(self.prefix), self.proj)


class TestForward(Base):
    def test_forward_roundtrip_and_layout(self):
        run_tool(self.prefix, self.j, 'forward', self.hashes)
        self.assert_expert_major()
        R.verify_all(self.prefix, self.hashes, log=lambda *_: None)
        self.assertNotEqual(read(self.prefix + '.idx'), self.orig_idx)
        self.assertEqual(read(self.prefix + '.idx.tensor-major'), self.orig_idx)
        self.assertEqual(len(os.listdir(self.j)), 1)  # only state.json: journals removed
        # region sizes unchanged: the file is padded up to the aligned region end
        last = R.load_idx(self.prefix + '.idx')[-1]
        self.assertGreaterEqual(os.path.getsize(self.prefix + '.bin'), len(self.orig_bin))
        # padding bytes are zero: every byte not inside a projection is 0
        b = read(self.prefix + '.bin')
        mask = bytearray(len(b))
        for _, dst, n in R.load_idx(self.prefix + '.idx'):
            mask[dst:dst + n] = b'\1' * n
        self.assertFalse(any(x and not m for x, m in zip(b, mask)))

    def test_forward_nonzero_start(self):
        shutil.rmtree(self.d)
        os.makedirs(self.d)
        self.prefix, self.proj = build(self.d, start=3 * PAGE)
        R.hash_all(self.prefix, self.hashes, log=lambda *_: None)
        run_tool(self.prefix, self.j, 'forward', self.hashes)
        self.assert_expert_major()

    def test_reverse_of_forward_is_identical(self):
        run_tool(self.prefix, self.j, 'forward', self.hashes)
        run_tool(self.prefix, os.path.join(self.d, 'jr'), 'reverse', self.hashes)
        self.assertEqual(read(self.prefix + '.bin'), self.orig_bin)  # incl. size and padding
        self.assertEqual(read(self.prefix + '.idx'), self.orig_idx)

    def test_double_forward_refused(self):
        run_tool(self.prefix, self.j, 'forward', self.hashes)
        with self.assertRaises(R.RepackError):
            run_tool(self.prefix, os.path.join(self.d, 'j2'), 'forward', self.hashes)

    def test_reverse_on_tensor_major_refused(self):
        with self.assertRaisesRegex(R.RepackError, 'not in expert-major layout'):
            run_tool(self.prefix, self.j, 'reverse', self.hashes)
        self.assertEqual(read(self.prefix + '.bin'), self.orig_bin)


class TestCrash(Base):
    def check_other_blocks_consistent(self, b):
        """Outside block b's write window every other block must read correctly through the current idx."""
        lines = R.load_idx(self.prefix + '.idx')
        bn = read(self.prefix + '.bin')
        for i, (src, dst, n) in enumerate(lines):
            if i // (3 * E) != b:
                self.assertEqual(bn[dst:dst + n], self.proj[src], 'idx line %d' % i)

    def crash_resume(self, mode_pre, phase, block, scribble=False):
        self.crash_at(phase, block, scribble)
        with self.assertRaises(R.Crash):
            run_tool(self.prefix, self.j, 'forward', self.hashes)
        R.CRASH = None
        self.check_other_blocks_consistent(block)
        run_tool(self.prefix, self.j, 'forward', self.hashes)  # resume
        self.assert_expert_major()
        R.verify_all(self.prefix, self.hashes, log=lambda *_: None)
        return read(self.prefix + '.bin'), read(self.prefix + '.idx')

    def test_crash_every_phase_every_block_then_resume(self):
        ref_dir = tempfile.mkdtemp(prefix='s74r_', dir=os.environ.get('S74_TMP'))
        rp, _ = build(ref_dir)
        rh = os.path.join(ref_dir, 'h')
        R.hash_all(rp, rh, log=lambda *_: None)
        run_tool(rp, os.path.join(ref_dir, 'j'), 'forward', rh)
        ref_bin, ref_idx = read(rp + '.bin'), read(rp + '.idx')
        shutil.rmtree(ref_dir)
        n = 0
        for phase in PHASES:
            for block in range(NB):
                shutil.rmtree(self.d)
                os.makedirs(self.d)
                self.prefix, self.proj = build(self.d)
                R.hash_all(self.prefix, self.hashes, log=lambda *_: None)
                b, i = self.crash_resume('x', phase, block, scribble=(phase == 'write_partial'))
                self.assertEqual(b, ref_bin, '%s:%d bin differs from uninterrupted run' % (phase, block))
                self.assertEqual(i, ref_idx, '%s:%d idx differs' % (phase, block))
                n += 1
        self.assertEqual(n, len(PHASES) * NB)

    def test_crash_every_phase_reverse(self):
        for phase in PHASES:
            for block in range(NB):
                shutil.rmtree(self.d)
                os.makedirs(self.d)
                self.prefix, self.proj = build(self.d)
                R.hash_all(self.prefix, self.hashes, log=lambda *_: None)
                run_tool(self.prefix, self.j, 'forward', self.hashes)
                jr = os.path.join(self.d, 'jr')
                self.crash_at(phase, block, False)
                with self.assertRaises(R.Crash):
                    run_tool(self.prefix, jr, 'reverse', self.hashes)
                R.CRASH = None
                run_tool(self.prefix, jr, 'reverse', self.hashes)
                self.assertEqual(read(self.prefix + '.bin'), self.orig_bin, '%s:%d' % (phase, block))
                self.assertEqual(read(self.prefix + '.idx'), self.orig_idx)

    def test_double_crash(self):
        self.crash_at('state_journaled', 1)
        with self.assertRaises(R.Crash):
            run_tool(self.prefix, self.j, 'forward', self.hashes)
        self.crash_at('write_partial', 1, scribble=True)
        with self.assertRaises(R.Crash):
            run_tool(self.prefix, self.j, 'forward', self.hashes)
        self.crash_at('state_written', 1)
        with self.assertRaises(R.Crash):
            run_tool(self.prefix, self.j, 'forward', self.hashes)
        R.CRASH = None
        run_tool(self.prefix, self.j, 'forward', self.hashes)
        self.assert_expert_major()

    def test_hard_kill_subprocess(self):
        env = dict(os.environ, REPACK_KILL_AT='write_partial:1')
        argv = [sys.executable, TOOL, '--prefix', self.prefix, '--mode', 'forward', '--hashes', self.hashes,
                '--journal-dir', self.j, '--experts', str(E)]
        r = subprocess.run(argv, env=env, capture_output=True)
        self.assertEqual(r.returncode, 137, r.stderr)
        env.pop('REPACK_KILL_AT')
        r = subprocess.run(argv, env=env, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assert_expert_major()

    def test_unrelated_state_refused(self):
        self.crash_at('state_journaled', 0)
        with self.assertRaises(R.Crash):
            run_tool(self.prefix, self.j, 'forward', self.hashes)
        R.CRASH = None
        with self.assertRaisesRegex(R.RepackError, 'state.json belongs to'):
            run_tool(self.prefix, self.j, 'reverse', self.hashes)


class TestCorruption(Base):
    def test_corrupt_journal_refused_and_file_untouched(self):
        self.crash_at('state_journaled', 1)
        with self.assertRaises(R.Crash):
            run_tool(self.prefix, self.j, 'forward', self.hashes)
        R.CRASH = None
        jp = os.path.join(self.j, 'journal.1')
        data = bytearray(read(jp))
        data[100] ^= 0xFF
        open(jp, 'wb').write(data)
        before = read(self.prefix + '.bin')
        with self.assertRaisesRegex(R.RepackError, 'journal 1 is corrupt'):
            run_tool(self.prefix, self.j, 'forward', self.hashes)
        self.assertEqual(read(self.prefix + '.bin'), before)

    def test_verify_catches_corrupted_byte_after_write(self):
        def hook(p, b):
            if p == 'written_before_fsync' and b == 1:
                fd = os.open(self.prefix + '.bin', os.O_RDWR)
                lines = R.load_idx(self.prefix + '.idx.tensor-major')
                blk = R.Plan(lines, E, [1, 2, 0], 'tensor-major', 'expert-major').blocks[1]
                at = blk['new'][1 * E + 3] + 5  # a gate projection, expert 3
                os.pwrite(fd, bytes([os.pread(fd, 1, at)[0] ^ 1]), at)
                os.close(fd)
        R.CRASH = hook
        with self.assertRaisesRegex(R.RepackError, r'HASH MISMATCH block 1 tensor 1 expert 3'):
            run_tool(self.prefix, self.j, 'forward', self.hashes)
        R.CRASH = None
        # state stays 'written', the idx was not advanced past block 0, journal still there
        st = R.json.load(open(os.path.join(self.j, 'state.json'))) if hasattr(R, 'json') else None
        self.assertEqual((st['block'], st['phase'], st['completed']), (1, 'written', 1))
        self.assertTrue(os.path.exists(os.path.join(self.j, 'journal.1')))
        # resume without --reapply fails the same way; with --reapply the journal fixes it
        with self.assertRaises(R.RepackError):
            run_tool(self.prefix, self.j, 'forward', self.hashes)
        run_tool(self.prefix, self.j, 'forward', self.hashes, reapply=True)
        self.assert_expert_major()

    def test_final_verify_catches_corrupted_byte(self):
        run_tool(self.prefix, self.j, 'forward', self.hashes)
        fd = os.open(self.prefix + '.bin', os.O_RDWR)
        dst = R.load_idx(self.prefix + '.idx')[2 * E * 3 + 4][1]
        os.pwrite(fd, b'\x42', dst)
        os.close(fd)
        with self.assertRaisesRegex(R.RepackError, 'HASH MISMATCH'):
            R.verify_all(self.prefix, self.hashes, log=lambda *_: None)

    def test_wrong_hashes_refuse_before_any_write(self):
        bad = os.path.join(self.d, 'bad.txt')
        lines = open(self.hashes).read().split('\n')
        lines[E * 3 + 2] = '0' * 64  # block 1
        open(bad, 'w').write('\n'.join(lines))
        with self.assertRaisesRegex(R.RepackError, 'journal-vs-hashes: HASH MISMATCH block 1'):
            run_tool(self.prefix, self.j, 'forward', bad)
        # block 0 was converted, block 1 never written: its bytes are the original
        lines_ = R.load_idx(self.prefix + '.idx')
        b = read(self.prefix + '.bin')
        for i, (src, dst, n) in enumerate(lines_):
            if i // (3 * E) != 0:
                self.assertEqual(b[dst:dst + n], self.proj[src])

    def test_hash_file_wrong_length_refused(self):
        open(self.hashes, 'a').write('')
        short = os.path.join(self.d, 's.txt')
        open(short, 'w').write('\n'.join(open(self.hashes).read().split('\n')[:5]))
        with self.assertRaisesRegex(R.RepackError, 'hash file has'):
            run_tool(self.prefix, self.j, 'forward', short)


class TestDryRun(Base):
    def snapshot(self):
        out = {}
        for root, dirs, files in os.walk(self.d):
            for f in files + dirs:
                p = os.path.join(root, f)
                st = os.stat(p)
                out[p] = (st.st_size, st.st_mtime_ns, hashlib.sha256(read(p)).hexdigest() if os.path.isfile(p) else '')
        return out

    def test_dry_run_writes_nothing(self):
        before = self.snapshot()
        run_tool(self.prefix, self.j, 'forward', self.hashes, dry_run=True)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(os.path.exists(self.j))

    def test_dry_run_cli(self):
        before = self.snapshot()
        r = subprocess.run([sys.executable, TOOL, '--prefix', self.prefix, '--mode', 'forward', '--hashes',
                            self.hashes, '--journal-dir', self.j, '--experts', str(E), '--dry-run'],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('nothing written', r.stdout)
        self.assertEqual(self.snapshot(), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
