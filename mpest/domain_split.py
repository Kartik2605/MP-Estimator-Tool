#!/usr/bin/env python3
"""MP-Estimator, domain_split: where the spatial mixed-precision (SMP) split falls.

SMP keeps FP64 in the planes j = 1 .. NJ_split (e.g. near a wall, where an indicator such as the strain
rate is large) and runs the remaining planes in FP32. The split plane is the first plane whose maximum
indicator is below SPLIT_CUTOFF (or NJ_SPLIT, if set). With NJ_ghost ghost planes on each side:
    N64 = NJ_split + NJ_ghost                 FP64 planes
    N32 = NJ - NJ_split + 1 + NJ_ghost        FP32 planes
    f   = N32 / (N64 + N32)                   FP32 fraction of the computed planes

SPLIT_FORMAT = 'text'     two columns per line: plane index j (1..NJ), max of the indicator over that plane
                          ('#' comments allowed). Write it from your solver or a post-processing script.
SPLIT_FORMAT = 'fortran'  little-endian Fortran unformatted sequential file of the 3D indicator:
                            record 1: nblocks (int32);  record 2: (NI, NJ, NK, 1) per block (int32)
                            record 3..: the field of each block, i fastest, then j, then k (real32 or real64)
                          The plane maximum is taken over i and k; with several blocks the last block that
                          has a plane below the cutoff decides.
SPLIT_FILE = None         no file: NJ_SPLIT is used with NJ = PARAMS[SPLIT_DIM].

  python3 mpest/domain_split.py <case folder>
"""
import array
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import case_arg, need, rel  # noqa: E402


def read_fortran(path):
    """Plane maxima [(NJ, [max over i,k of plane j])] per block of a Fortran unformatted 3D field."""
    with open(path, 'rb') as f:
        def rec():
            head = f.read(4)
            if len(head) < 4:
                sys.exit('%s ends early: not a Fortran unformatted sequential file' % path)
            n = struct.unpack('<i', head)[0]
            d = f.read(n)
            if struct.unpack('<i', f.read(4))[0] != n:
                sys.exit('%s: record markers do not match (not little-endian sequential unformatted?)' % path)
            return d
        nb = struct.unpack('<i', rec())[0]
        dims = struct.unpack('<%di' % (4 * nb), rec())
        out = []
        for b in range(nb):
            ni, nj, nk = dims[4 * b:4 * b + 3]
            d = rec()
            word = len(d) // (ni * nj * nk)
            if word not in (4, 8) or word * ni * nj * nk != len(d):
                sys.exit('block %d: %d bytes do not fit %dx%dx%d reals' % (b + 1, len(d), ni, nj, nk))
            a = array.array('d' if word == 8 else 'f')
            a.frombytes(d)
            out.append((nj, [max(max(a[k * ni * nj + j * ni:k * ni * nj + (j + 1) * ni]) for k in range(nk))
                             for j in range(nj)]))
    return out


def read_text(path):
    """[(NJ, plane maxima)] from a two-column text file (j, max indicator)."""
    rows = []
    for line in open(path):
        t = line.split('#')[0].split()
        if t:
            rows.append((int(t[0]), float(t[1])))
    rows.sort()
    if [j for j, _ in rows] != list(range(1, len(rows) + 1)):
        sys.exit('%s: plane indices must run 1..NJ without gaps' % path)
    return [(len(rows), [v for _, v in rows])]


def split(blocks, cutoff, ghost, nj_split):
    """First plane below cutoff (last block that finds one wins), or the fixed nj_split."""
    res = None
    for b, (nj, pm) in enumerate(blocks):
        j = nj_split if nj_split else next((j + 1 for j, m in enumerate(pm) if m < cutoff), None)
        if j is not None:
            if not 1 <= j <= nj:
                sys.exit('NJ_SPLIT = %d is outside 1..%d' % (j, nj))
            res = dict(block=b + 1, nj=nj, nj_split=j, plane_max=pm, at_split=pm[j - 1] if pm else None)
    if res is None:
        return None
    nj, js = res['nj'], res['nj_split']
    res['n64'] = js + ghost
    res['n32'] = nj - js + 1 + ghost
    res['f'] = res['n32'] / (res['n64'] + res['n32'])
    return res


def run(c):
    if c.NJ_SPLIT is None and c.SPLIT_CUTOFF is None:
        sys.exit('set SPLIT_CUTOFF or NJ_SPLIT in estimator_cfg.py')
    if c.SPLIT_FILE:
        need(c.SPLIT_FILE)
        if c.SPLIT_FORMAT not in ('text', 'fortran'):
            sys.exit("SPLIT_FORMAT must be 'text' or 'fortran'")
        blocks = read_text(c.SPLIT_FILE) if c.SPLIT_FORMAT == 'text' else read_fortran(c.SPLIT_FILE)
    elif c.NJ_SPLIT:
        blocks = [(c.PARAMS[c.SPLIT_DIM], [])]
    else:
        sys.exit('SPLIT_CUTOFF needs a SPLIT_FILE')
    r = split(blocks, c.SPLIT_CUTOFF, c.NJ_GHOST, c.NJ_SPLIT)
    if r is None:
        low = min(min(pm) for _, pm in blocks)
        sys.exit('no plane has a max indicator below %g, so SMP would be all FP64.\n'
                 'The quietest plane has max %.4f: use a cutoff above that.' % (c.SPLIT_CUTOFF, low))
    if r['nj'] != c.PARAMS[c.SPLIT_DIM]:
        sys.exit('the split file has NJ = %d planes but PARAMS[%r] = %d' % (r['nj'], c.SPLIT_DIM, c.PARAMS[c.SPLIT_DIM]))
    with open(c.SPLIT_OUT, 'w') as f:
        f.write('# MP-Estimator, domain_split: SMP split plane\n')
        f.write('# split_file = %s\n# split_format = %s\n# blocks = %d\n' % (rel(c, c.SPLIT_FILE), c.SPLIT_FORMAT, len(blocks)))
        f.write('# cutoff = %s\n# nj_ghost = %d\n' % ('- (NJ_split fixed)' if c.NJ_SPLIT else '%g' % c.SPLIT_CUTOFF, c.NJ_GHOST))
        f.write('# split_block = %d\n# NJ = %d\n' % (r['block'], r['nj']))
        f.write('# NJ_split = %d\n# N64 = %d\n# N32 = %d\n# f = %.6f\n' % (r['nj_split'], r['n64'], r['n32'], r['f']))
        if r['plane_max']:
            f.write('# max_indicator_at_split = %.6f\n' % r['at_split'])
            f.write('# columns: j max_indicator   (block %d)\n' % r['block'])
            for j, m in enumerate(r['plane_max'], 1):
                f.write('%5d %12.6f\n' % (j, m))
    print('domain split: NJ_split = %d  N64 = %d  N32 = %d  f = %.4f  (%s, ghost %d) -> %s'
          % (r['nj_split'], r['n64'], r['n32'], r['f'], 'fixed' if c.NJ_SPLIT else 'cutoff %g' % c.SPLIT_CUTOFF,
             c.NJ_GHOST, c.SPLIT_OUT))
    return r


if __name__ == '__main__':
    run(case_arg(__doc__))
