#!/usr/bin/env python3
"""Spec 74 T2: in-place, crash-safe, resumable repack of experts.bin.

experts.idx has one line "src dst bytes" per expert projection, n = block*3*E + t*E + e
(t = tensor in GGUF order: down, gate, up; e = expert).  The idx LINE order never changes;
only dst does.  Two layouts of a block's region (the 3 tensors, contiguous, 16 KiB aligned
projections, region size identical in both):

  tensor-major  [t0 e0..eE-1][t1 e0..][t2 e0..]            (today)
  expert-major  for e: [z0][z1][z2]   with z order = --order (default 1,2,0 = gate, up, down)

Modes:  hash | forward | reverse | verify     (see --help).  Stdlib only, one-off tooling.

Safety design (per block b):
  1 journal   copy the region to journal.<b>.tmp, fsync, rename, hash-check it against --hashes
              (refuses to touch the file when the hashes do not describe the current bytes)
  2 state     state.json = {block b, phase journaled, journal sha}          (atomic rename)
  3 write     rewrite the region from the journal, fsync, state phase written
  4 verify    every projection of b read through the NEW placement == --hashes; phase verified
  5 finish    atomic rewrite of experts.idx (blocks 0..b new, rest old), completed=b+1, drop journal
Resume: phase journaled -> redo 3; written -> redo 4; verified -> redo 5; none -> redo 1 (file
untouched before state=journaled).  experts.idx therefore describes every block except the one
inside its write window (journaled..verified); the engine must not run during a repack.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

PAGE = 16384
CHUNK = 32 << 20
CRASH = None  # test hook: CRASH(phase, block) may raise Crash


class Crash(BaseException):
    """Injected by tests; BaseException so no handler in the tool swallows it."""


class RepackError(Exception):
    pass


def crashpoint(phase, block):
    if CRASH is not None:
        CRASH(phase, block)


def al(n):
    return (n + PAGE - 1) // PAGE * PAGE


def fsync(fd):
    try:
        if fcntl is not None and hasattr(fcntl, 'F_FULLFSYNC'):
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
    except OSError:
        pass
    os.fsync(fd)


def fsync_dir(path):
    fd = os.open(path or '.', os.O_RDONLY)
    try:
        fsync(fd)
    finally:
        os.close(fd)


def nocache(fd):
    try:
        if fcntl is not None and hasattr(fcntl, 'F_NOCACHE'):
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    except OSError:
        pass


def atomic_write(path, data):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(os.path.dirname(path))


def load_idx(path):
    lines = []
    with open(path) as f:
        for ln in f:
            p = ln.split()
            if not p:
                continue
            if len(p) != 3:
                raise RepackError('bad idx line: %r' % ln)
            lines.append(tuple(int(x) for x in p))
    return lines


def idx_bytes(lines):
    return ''.join('%d %d %d\n' % l for l in lines).encode()


def pread_exact(fd, n, off):
    out = bytearray()
    while len(out) < n:
        b = os.pread(fd, n - len(out), off + len(out))
        if not b:
            break
        out += b
    return bytes(out)


def pwrite_all(fd, data, off):
    mv = memoryview(data)
    while len(mv):
        n = os.pwrite(fd, mv, off)
        mv = mv[n:]
        off += n


# ---------------------------------------------------------------- layout

def place(sizes, start, layout, order):
    """sizes: list of 3E sizes in idx line order. -> list of dst (idx line order), region length."""
    E = len(sizes) // 3
    dst = [0] * len(sizes)
    pos = start
    if layout == 'tensor-major':
        for t in range(3):
            for e in range(E):
                dst[t * E + e] = pos
                pos += al(sizes[t * E + e])
    elif layout == 'expert-major':
        for e in range(E):
            for t in order:
                dst[t * E + e] = pos
                pos += al(sizes[t * E + e])
    else:
        raise RepackError('layout ' + layout)
    return dst, pos - start


class Plan:
    """Per-block placement in both layouts, derived from (and checked against) the FROM-layout idx."""

    def __init__(self, base_lines, experts, order, from_layout, to_layout):
        if len(base_lines) % (3 * experts):
            raise RepackError('idx has %d lines, not a multiple of 3*%d' % (len(base_lines), experts))
        self.E = experts
        self.order = order
        self.nblocks = len(base_lines) // (3 * experts)
        self.blocks = []  # dicts
        pos = min(l[1] for l in base_lines[:3 * experts])
        for b in range(self.nblocks):
            seg = base_lines[b * 3 * experts:(b + 1) * 3 * experts]
            sizes = [s[2] for s in seg]
            for t in range(3):
                if len({sizes[t * experts + e] for e in range(experts)}) != 1:
                    raise RepackError('block %d tensor %d: projection sizes differ' % (b, t))
            old, rl = place(sizes, pos, from_layout, order)
            if old != [s[1] for s in seg]:
                raise RepackError('block %d: idx is not in %s layout (wrong mode, or already converted?)'
                                  % (b, from_layout))
            new, rl2 = place(sizes, pos, to_layout, order)
            assert rl == rl2
            self.blocks.append({'start': pos, 'len': rl, 'sizes': sizes, 'old': old, 'new': new,
                                'src': [s[0] for s in seg]})
            pos += rl
        self.end = pos  # aligned end of the last region
        last = self.blocks[-1]
        # unpadded end of the last projection in each layout
        self.tail = {}
        for name, key in ((from_layout, 'old'), (to_layout, 'new')):
            self.tail[name] = max(d + s for d, s in zip(last[key], last['sizes']))

    def idx_lines(self, base_lines, upto, which='new'):
        """Lines: blocks < upto in the new placement, the rest as in base."""
        out = []
        for b, blk in enumerate(self.blocks):
            for i in range(3 * self.E):
                src, dst, by = base_lines[b * 3 * self.E + i]
                out.append((src, blk['new'][i] if b < upto else dst, by))
        return out


# ---------------------------------------------------------------- repacker

class Repacker:
    def __init__(self, prefix, mode, hashes, journal_dir, experts, order, dry_run=False, reapply=False,
                 log=print):
        assert mode in ('forward', 'reverse')
        self.prefix = prefix
        self.bin = prefix + '.bin'
        self.idx = prefix + '.idx'
        self.mode = mode
        self.from_layout, self.to_layout = (('tensor-major', 'expert-major') if mode == 'forward'
                                            else ('expert-major', 'tensor-major'))
        self.base_path = '%s.idx.%s' % (prefix, self.from_layout)
        self.jdir = journal_dir
        self.hashes = [ln.strip() for ln in open(hashes).read().split('\n') if ln.strip()] if hashes else None
        self.experts = experts
        self.order = order
        self.dry = dry_run
        self.reapply = reapply
        self.log = log
        self.state_path = os.path.join(journal_dir, 'state.json')

    # --- state
    def load_state(self):
        if os.path.exists(self.state_path):
            return json.load(open(self.state_path))
        return None

    def save_state(self, st):
        atomic_write(self.state_path, json.dumps(st, sort_keys=True).encode())

    def jpath(self, b, tmp=False):
        return os.path.join(self.jdir, 'journal.%d%s' % (b, '.tmp' if tmp else ''))

    # --- main
    def run(self):
        st = self.load_state()
        if st and (st['mode'] != self.mode or st['prefix'] != self.prefix):
            raise RepackError('state.json belongs to %s of %s, not %s of %s'
                              % (st['mode'], st['prefix'], self.mode, self.prefix))
        if self.hashes is None:
            raise RepackError('--hashes is required (hash the OLD layout first: --mode hash)')
        # the FROM-layout idx: the saved base on resume, else the current idx
        if st:
            if not os.path.exists(self.base_path):
                raise RepackError('state exists but %s is missing' % self.base_path)
            base_lines = load_idx(self.base_path)
        else:
            base_lines = load_idx(self.idx)
        plan = Plan(base_lines, self.experts, self.order, self.from_layout, self.to_layout)
        if len(self.hashes) != len(base_lines):
            raise RepackError('hash file has %d lines, idx has %d' % (len(self.hashes), len(base_lines)))
        need = max(b['len'] for b in plan.blocks)
        self.log('%s: %d blocks, %d projections, largest region %.3f GB, new tail %d (old %d)'
                 % (self.mode, plan.nblocks, len(base_lines), need / 1e9, plan.tail[self.to_layout],
                    plan.tail[self.from_layout]))
        if self.dry:
            probe = self.jdir if os.path.isdir(self.jdir) else os.path.dirname(os.path.abspath(self.jdir))
            free = shutil.disk_usage(probe).free
            self.log('dry-run: journal needs %d B, free %d B; resume state: %s'
                     % (need, free, 'none' if not st else {k: st[k] for k in ('completed', 'block', 'phase')}))
            if free < need + (1 << 30):
                raise RepackError('dry-run: not enough free space for the journal')
            self.log('dry-run: nothing written')
            return
        os.makedirs(self.jdir, exist_ok=True)
        if shutil.disk_usage(self.jdir).free < need + (1 << 30):
            raise RepackError('not enough free space for the journal')
        if not st:
            if os.path.exists(self.base_path):
                if open(self.base_path, 'rb').read() != open(self.idx, 'rb').read():
                    raise RepackError('%s exists and differs from the current idx; refusing' % self.base_path)
            else:
                atomic_write(self.base_path, open(self.idx, 'rb').read())
            st = {'mode': self.mode, 'prefix': self.prefix, 'completed': 0, 'block': None,
                  'phase': None, 'journal_sha': None}
            self.save_state(st)
        for name in os.listdir(self.jdir):  # leftovers of finished blocks / half-built journals
            if name.endswith('.tmp') and name.startswith('journal.'):
                os.unlink(os.path.join(self.jdir, name))
            elif name.startswith('journal.') and int(name.split('.')[1]) < st['completed']:
                os.unlink(os.path.join(self.jdir, name))
        self.fd = os.open(self.bin, os.O_RDWR)
        nocache(self.fd)
        try:
            for b in range(st['completed'], plan.nblocks):
                self.do_block(plan, base_lines, b, st)
        finally:
            os.close(self.fd)
        self.log('done: %d blocks %s' % (plan.nblocks, self.mode))

    # --- one block
    def hash_ok(self, plan, b, read_at, key, what):
        blk = plan.blocks[b]
        for i in range(3 * plan.E):
            n = b * 3 * plan.E + i
            data = read_at(blk[key][i], blk['sizes'][i])
            if len(data) != blk['sizes'][i]:
                raise RepackError('%s: block %d line %d short read' % (what, b, n))
            if hashlib.sha256(data).hexdigest() != self.hashes[n]:
                t, e = divmod(i, plan.E)
                raise RepackError('%s: HASH MISMATCH block %d tensor %d expert %d (idx line %d)'
                                  % (what, b, t, e, n))

    def do_block(self, plan, base_lines, b, st):
        blk = plan.blocks[b]
        if st['block'] == b:
            phase = st['phase']
        else:
            phase = None
        if phase is None:
            self.step_journal(plan, b, st)
            phase = 'journaled'
        if phase == 'journaled' or (phase == 'written' and self.reapply):
            self.step_write(plan, b, st)
            phase = 'written'
        if phase == 'written':
            self.step_verify(plan, b, st)
            phase = 'verified'
        if phase == 'verified':
            self.step_finish(plan, base_lines, b, st)
        self.log('block %d/%d %s ok' % (b + 1, plan.nblocks, self.mode))

    def step_journal(self, plan, b, st):
        blk = plan.blocks[b]
        for p in (self.jpath(b, True),):
            if os.path.exists(p):
                os.unlink(p)
        h = hashlib.sha256()
        tmp = self.jpath(b, True)
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        nocache(fd)
        try:
            off = 0
            half = False
            while off < blk['len']:
                n = min(CHUNK, blk['len'] - off)
                data = pread_exact(self.fd, n, blk['start'] + off)
                if len(data) < n:  # region tail past EOF (unpadded last projection): zeros
                    data += b'\0' * (n - len(data))
                pwrite_all(fd, data, off)
                h.update(data)
                off += n
                if not half and off * 2 >= blk['len']:
                    half = True
                    crashpoint('journal_partial', b)
            fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, self.jpath(b))
        fsync_dir(self.jdir)
        crashpoint('journal_renamed', b)
        # the journal must be the OLD layout and match the pre-recorded hashes, else never write
        jfd = os.open(self.jpath(b), os.O_RDONLY)
        try:
            self.hash_ok(plan, b, lambda o, n: pread_exact(jfd, n, o - blk['start']), 'old', 'journal-vs-hashes')
        finally:
            os.close(jfd)
        st.update(block=b, phase='journaled', journal_sha=h.hexdigest())
        self.save_state(st)
        crashpoint('state_journaled', b)

    def journal_check(self, b, st):
        h = hashlib.sha256()
        with open(self.jpath(b), 'rb') as f:
            while True:
                d = f.read(CHUNK)
                if not d:
                    break
                h.update(d)
        if h.hexdigest() != st['journal_sha']:
            raise RepackError('journal %d is corrupt (sha mismatch); refusing to write from it' % b)

    def step_write(self, plan, b, st):
        blk = plan.blocks[b]
        self.journal_check(b, st)
        # a region that ends past EOF (last block): extend with zeros first (idempotent)
        if os.fstat(self.fd).st_size < blk['start'] + blk['len']:
            os.ftruncate(self.fd, blk['start'] + blk['len'])
        jfd = os.open(self.jpath(b), os.O_RDONLY)
        nocache(jfd)
        try:
            order = sorted(range(3 * plan.E), key=lambda i: blk['new'][i])
            buf = bytearray()
            buf_at = blk['start']
            pos = blk['start']
            half = False
            for k, i in enumerate(order):
                d, sz = blk['new'][i], blk['sizes'][i]
                assert d >= pos
                buf += b'\0' * (d - pos)
                buf += pread_exact(jfd, sz, blk['old'][i] - blk['start'])
                pos = d + sz
                if len(buf) >= CHUNK:
                    pwrite_all(self.fd, buf, buf_at)
                    buf_at += len(buf)
                    buf = bytearray()
                if not half and k * 2 >= len(order):
                    half = True
                    pwrite_all(self.fd, buf, buf_at)
                    buf_at += len(buf)
                    buf = bytearray()
                    crashpoint('write_partial', b)
            buf += b'\0' * (blk['start'] + blk['len'] - pos)
            pwrite_all(self.fd, buf, buf_at)
        finally:
            os.close(jfd)
        crashpoint('written_before_fsync', b)
        fsync(self.fd)
        st.update(phase='written')
        self.save_state(st)
        crashpoint('state_written', b)

    def step_verify(self, plan, b, st):
        self.hash_ok(plan, b, lambda o, n: pread_exact(self.fd, n, o), 'new', 'verify')
        crashpoint('verified_before_state', b)
        st.update(phase='verified')
        self.save_state(st)
        crashpoint('state_verified', b)

    def step_finish(self, plan, base_lines, b, st):
        # reverse: the file ends at the unpadded end of the last projection of the target layout
        if b == plan.nblocks - 1 and self.mode == 'reverse':
            os.ftruncate(self.fd, plan.tail[self.to_layout])
            fsync(self.fd)
        lines = plan.idx_lines(base_lines, b + 1)
        atomic_write(self.idx, idx_bytes(lines))
        crashpoint('idx_written', b)
        st.update(completed=b + 1, block=None, phase=None, journal_sha=None)
        self.save_state(st)
        crashpoint('state_done', b)
        if os.path.exists(self.jpath(b)):
            os.unlink(self.jpath(b))
        crashpoint('journal_deleted', b)


# ---------------------------------------------------------------- hash / verify

def hash_all(prefix, out_path, log=print):
    lines = load_idx(prefix + '.idx')
    fd = os.open(prefix + '.bin', os.O_RDONLY)
    nocache(fd)
    out = []
    try:
        for n, (src, dst, by) in enumerate(lines):
            data = pread_exact(fd, by, dst)
            if len(data) != by:
                raise RepackError('idx line %d: short read at %d' % (n, dst))
            out.append(hashlib.sha256(data).hexdigest())
            if (n + 1) % 8192 == 0:
                log('  hashed %d/%d' % (n + 1, len(lines)))
    finally:
        os.close(fd)
    atomic_write(out_path, ('\n'.join(out) + '\n').encode())
    log('wrote %d hashes to %s' % (len(out), out_path))


def verify_all(prefix, hashes_path, log=print):
    lines = load_idx(prefix + '.idx')
    hashes = [l.strip() for l in open(hashes_path)]
    if len(hashes) != len(lines):
        raise RepackError('hash file has %d lines, idx %d' % (len(hashes), len(lines)))
    fd = os.open(prefix + '.bin', os.O_RDONLY)
    nocache(fd)
    try:
        for n, (src, dst, by) in enumerate(lines):
            data = pread_exact(fd, by, dst)
            if len(data) != by or hashlib.sha256(data).hexdigest() != hashes[n]:
                raise RepackError('verify: HASH MISMATCH idx line %d (src %d dst %d)' % (n, src, dst))
    finally:
        os.close(fd)
    log('verify: all %d projections match' % len(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prefix', required=True, help='path without .bin/.idx')
    ap.add_argument('--mode', required=True, choices=['hash', 'forward', 'reverse', 'verify'])
    ap.add_argument('--hashes', help='hash file (one sha256 per idx line, idx line order)')
    ap.add_argument('--journal-dir', help='journal + state directory (same volume as the .bin)')
    ap.add_argument('--experts', type=int, default=512)
    ap.add_argument('--order', default='1,2,0', help='idx tensor index of z0,z1,z2 (default gate,up,down)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--reapply', action='store_true',
                    help='on resume at phase written, rewrite from the journal again (after a failed verify)')
    a = ap.parse_args(argv)
    kill = os.environ.get('REPACK_KILL_AT')  # test only: "phase:block" -> hard exit like kill -9
    if kill:
        kphase, kblock = kill.split(':')
        global CRASH

        def CRASH(phase, block):
            if phase == kphase and block == int(kblock):
                os._exit(137)
    try:
        if a.mode == 'hash':
            if not a.hashes:
                raise RepackError('--hashes is the output path for --mode hash')
            if a.dry_run:
                print('dry-run: would hash %s' % a.prefix)
                return 0
            hash_all(a.prefix, a.hashes)
        elif a.mode == 'verify':
            verify_all(a.prefix, a.hashes)
        else:
            if not a.journal_dir:
                raise RepackError('--journal-dir is required')
            order = [int(x) for x in a.order.split(',')]
            if sorted(order) != [0, 1, 2]:
                raise RepackError('--order must be a permutation of 0,1,2')
            Repacker(a.prefix, a.mode, a.hashes, a.journal_dir, a.experts, order, a.dry_run, a.reapply).run()
    except RepackError as e:
        print('ERROR: %s' % e, file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
