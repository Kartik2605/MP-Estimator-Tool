#!/usr/bin/env python3
"""MP-Estimator, source_scan: what each kernel touches in each strategy.

For every kernel r of the kernel profile it writes
    trips      iterations per launch of the innermost loop body
    jdep       1 if a loop runs over the split direction (SPLIT_DIM)
    rho_SP     bytes of the SP kernel / bytes of the DP kernel   (= sum e_a*w_SP(a) / sum e_a*w_DP(a) over its arrays)
    rho_AMP    bytes of the AMP kernel / bytes of the DP kernel
    sigma64, sigma32   share of the kernel in each SMP sub-domain (N64/NJ, N32/NJ; 1 and 1 without a split loop)
    rho_SMP    = sigma64 + sigma32*rho_SP
    cvt_AMP    FP32<->FP64 conversions per launch in AMP: one per element read or written of the arrays that are FP32 in
               AMP and FP64 in DP, times the iterations of the loops around that statement. An element read several
               times in the same loop body counts once, since the compiler loads and converts it once.

SCAN_MODE = 'fortran'  scans OpenACC Fortran sources. Kernels must be named <routine>_<line> (NVHPC), the line
    being the one of the !$acc directive (or the loop) that starts the kernel. From the DP_DIR sources it reads
    declarations (kind/real*N; default real = DP_REAL), allocate() statements with the IF blocks around them,
    !$acc [enter] data clauses (which arrays live on the GPU) and the loop nest of each kernel. Bounds and
    conditions are evaluated with PARAMS (+ Fortran parameter constants); IF branches ruled out by PARAMS
    flags are skipped. SP = the DP_DIR (or SP_DIR) sources with default real = SP_REAL; AMP = AMP_DIR, where the
    arrays kept in FP32 are declared real(4) (a name not declared there keeps its DP kind). SMP needs no source.
SCAN_MODE = 'table'    reads KERNEL_TABLE (columns: kernel jdep rho_SP rho_AMP cvt_AMP [trips]),
    for codes that are not OpenACC Fortran (CUDA, Kokkos, OpenMP, ...). See README.

  python3 mpest/source_scan.py <case folder>
"""
import collections
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import case_arg, need, read_header, rel  # noqa: E402

EXPR_SUBS = ()       # set from the case config in run(): (regex, replacement) pairs for bounds and conditions


# ------------------------------------------------------------------------------------------------
# Fortran scanning
DECL = re.compile(r'^\s*(real|integer|double\s+precision|logical|complex)\b(.*?)::(.*)$', re.I)
ROUT = re.compile(r'^\s*(?:(?:recursive|pure|elemental)\s+)*(subroutine|function|program|module)\s+(\w+)', re.I)
ENDR = re.compile(r'^\s*end\s*(subroutine|function|program|module)\b', re.I)
ALLOC = re.compile(r'^\s*allocate\s*\((.*)\)\s*$', re.I)
IFTHEN = re.compile(r'^\s*if\s*\((.*)\)\s*then\s*$', re.I)
ELSEIF = re.compile(r'^\s*else\s*if\s*\((.*)\)\s*then\s*$', re.I)
ACCDATA = re.compile(r'^!\$acc\s+(?:enter\s+)?data\b(.*)', re.I)
CLAUSE = re.compile(r'\b(copyin|copyout|copy|create|pcopyin|pcopy|pcreate|present_or_\w+)\s*\(', re.I)
DO = re.compile(r'^\s*(?:\w+\s*:\s*)?do\s+(\w+)\s*=\s*(.*)$', re.I)
ENDDO = re.compile(r'^\s*end\s*do\b', re.I)
TYPEDEF = re.compile(r'^\s*type\s*(?:,[^:]*)?(?:::)?\s*\w+\s*$', re.I)   # 'type pq', 'type, public :: pq'; not 'type(pq) :: a'
ENDTYPE = re.compile(r'^\s*end\s*type\b', re.I)
FOPS = [(r'\.eq\.', '=='), (r'\.ne\.', '!='), (r'\.gt\.', '>'), (r'\.ge\.', '>='), (r'\.lt\.', '<'),
        (r'\.le\.', '<='), (r'\.and\.', ' and '), (r'\.or\.', ' or '), (r'\.not\.', ' not '),
        (r'/=', '!='), (r'\.true\.', 'True'), (r'\.false\.', 'False')]
FORTRAN_WORDS = {'eq', 'ne', 'gt', 'ge', 'lt', 'le', 'and', 'or', 'not', 'true', 'false', 'eqv', 'neqv'}


def split_top(s):
    out, depth, cur = [], 0, ''
    for ch in s:
        depth += (ch == '(') - (ch == ')')
        if ch == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += ch
    return out + [cur.strip()] if cur.strip() else out


def paren(s, start):
    depth = 0
    for i in range(start, len(s)):
        depth += (s[i] == '(') - (s[i] == ')')
        if depth == 0:
            return s[start + 1:i]
    return s[start + 1:]


def strip_comment(line):
    s = line.strip()
    if s.lower().startswith('!$acc'):
        return s
    if s.startswith(('!', '#')):
        return ''
    return line.split('!')[0] if "'" not in line else line   # a line with a quote is kept whole: its '!' may be inside a string


def logical_lines(path):
    """(first line number, statement) with comments stripped and & continuations joined."""
    out, buf, first = [], '', None
    for no, raw in enumerate(open(path, errors='ignore'), 1):
        t = strip_comment(raw.rstrip('\n'))
        first = first or no
        if t.rstrip().endswith('&'):
            buf += t.rstrip()[:-1] + ' '
            continue
        out.append((first, (buf + t).strip()))
        buf, first = '', None
    return out


class Env(dict):
    def __missing__(self, k):
        return self.default


def subs(e):
    """EXPR_SUBS of the case applied to a lower-case expression."""
    for a, b in EXPR_SUBS:
        e = re.sub(a, b, e)
    return e


def feval(expr, env, default):
    e = expr.lower()
    for a, b in FOPS:
        e = re.sub(a, b, e)
    e = re.sub(r'(\d)d([+-]?\d)', r'\1e\2', e)
    e = subs(e)
    e = re.sub(r'(?<![<>=!])=(?!=)', '==', e)
    d = Env(env)
    d.default = default
    try:
        return eval(e, {'__builtins__': {}, 'max': max, 'min': min, 'int': int, 'abs': abs}, d)
    except Exception:
        return None


def flag_cond(cond, env):
    """True/False if the condition uses only case flags/parameters, None if it depends on the point."""
    names = set(re.findall(r'[a-z_]\w*', cond.lower())) - FORTRAN_WORDS
    if re.search(r'\w\s*\(', cond) or not names <= set(env):     # array/function call or loop index
        return None
    v = feval(cond, env, 0)
    return None if v is None else bool(v)


def dim_size(dims, env):
    n = 1
    for d in dims:
        lo, hi = d.split(':', 1) if ':' in d else ('1', d)
        if not hi.strip():
            return None                  # assumed shape
        lo, hi = feval(lo or '1', env, 1), feval(hi, env, 1)
        if lo is None or hi is None:
            return None
        n *= max(int(hi) - int(lo) + 1, 0)
    return n


def word_of(typ, attrs, default_real):
    a = attrs.lower().replace(' ', '')
    if typ.lower().startswith('double'):
        return 8
    m = re.match(r'(?:\*(\d+)|\((?:kind=)?(\w+)\))', a)
    k = (m.group(1) or m.group(2)) if m else None
    if typ.lower() in ('integer', 'logical'):
        return int(k) if k and k.isdigit() else 4
    return {'4': 4, '8': 8, 'real32': 4, 'real64': 8}.get(k, default_real) if k else default_real


class Source:
    """Declarations, allocations, device residency and routines of one build tree."""

    def __init__(self, directory, default_real, ext, skip):
        self.files = sorted(f for f in glob.glob(os.path.join(directory, '*'))   # sorted: same result on any file system
                            if f.endswith(tuple(ext)) and not any(s in os.path.basename(f).lower() for s in skip))
        if not self.files:
            sys.exit('no %s sources in %s' % ('/'.join(ext), directory))
        self.default_real = default_real
        self.decl, self.allocs, self.routines = {}, [], {}
        self.acc, self.params = set(), {}
        for f in self.files:
            self._scan(f)

    def _scan(self, path):
        scope, conds, in_type = 'module', [], False
        for _, t in logical_lines(path):
            if not t:
                continue
            if in_type or TYPEDEF.match(t):          # derived-type components are not variables
                in_type = not ENDTYPE.match(t)
                continue
            m = ROUT.match(t)
            if m:
                scope = 'module' if m.group(1).lower() == 'module' else m.group(2).lower()
                if scope != 'module':
                    self.routines.setdefault(scope, path)
                conds = []
                continue
            if ENDR.match(t):
                continue
            m = ACCDATA.match(t)
            if m:
                for c in CLAUSE.finditer(m.group(1)):
                    self.acc.update(re.match(r'\s*(\w+)', n).group(1).lower()
                                    for n in split_top(paren(m.group(1), c.end() - 1)) if re.match(r'\s*\w', n))
                continue
            m = DECL.match(t)
            if m:
                typ, attrs, ents = m.groups()
                w = word_of(typ, attrs.split(',')[0], self.default_real)
                dm = re.search(r'dimension\s*\(', attrs, re.I)
                gdims = split_top(paren(attrs, dm.end() - 1)) if dm else None
                for e in split_top(ents):
                    name = re.match(r'\s*(\w+)', e)
                    if not name:
                        continue
                    n = name.group(1).lower()
                    if 'parameter' in attrs.lower() and '=' in e:
                        v = feval(e.split('=', 1)[1], self.params, 1)
                        if isinstance(v, (int, float)):
                            self.params[n] = v
                    lhs = e.split('=')[0]
                    self.decl[(scope, n)] = (w, split_top(paren(lhs, lhs.index('('))) if '(' in lhs else gdims)
                continue
            m = ELSEIF.match(t)
            if m and conds:
                conds[-1] = ('not (%s) and (%s)' % (conds[-1][0], m.group(1)), False)
                continue
            m = IFTHEN.match(t)
            if m:
                conds.append((m.group(1), False))
            elif re.match(r'^\s*else\s*$', t, re.I) and conds:
                conds[-1] = (conds[-1][0], True)
            elif re.match(r'^\s*end\s*if\b', t, re.I) and conds:
                conds.pop()
            else:
                m = ALLOC.match(t)
                for e in split_top(m.group(1)) if m else ():
                    n = re.match(r'(\w+)\s*\(', e)
                    if n and not e.lower().startswith(('stat', 'source')):
                        self.allocs.append((scope, n.group(1).lower(), split_top(paren(e, e.index('('))), list(conds)))

    def word(self, routine, name):
        d = self.decl.get((routine, name)) or self.decl.get(('module', name))
        return d[0] if d else None

    def device_arrays(self, env):
        """name -> elements of arrays allocated for this input and put on the device."""
        out = {}
        for _, n, dims, conds in self.allocs:
            if n not in self.acc:
                continue
            ok = True
            for c, in_else in conds:
                v = feval(c, env, 0)                  # names missing from PARAMS count as 0
                ok &= (not v) if in_else else bool(v)
            s = dim_size(dims, env) if ok else None
            if s:
                out[n] = max(out.get(n, 0), s)
        return out


def element_refs(stmt):
    """{(name, index text, is_write)} of a lower-case statement or condition."""
    out = set()
    for m in re.finditer(r'\b([a-z_]\w*)\s*\(', stmt):
        idx = paren(stmt, m.end() - 1)
        write = not stmt[:m.start()].strip() and re.match(r'\s*=(?!=)', stmt[m.end() + len(idx) + 1:])
        out.add((m.group(1), re.sub(r'\s', '', idx), bool(write)))
    return out


def region(src, kernel, env, split_dim):
    """Loop nest of an OpenACC kernel named routine_line: trips, j dependence, arrays.

    arrays: name -> [references, references * iterations of the loops around them], each element once per loop body.
    """
    rout, _, line = kernel.rpartition('_')
    path = src.routines.get(rout)
    if not path or not line.isdigit():
        return None
    # ifs: per open IF block, True / False when a case flag decides it, None when it depends on the point
    # stack: open loops as (id, iterations of this loop and those around it)
    body, loops, stack, ifs = [], [], [], []
    add = lambda text: body.append((stack[-1], text.lower()))
    for no, t in logical_lines(path):
        if no < int(line):
            continue
        tl = t.lower()
        if tl.startswith('!$acc') or not t:
            continue
        live = False not in ifs
        m = DO.match(t)
        if m:
            b = split_top(m.group(2))
            lo, hi = b[0], b[1] if len(b) > 1 else '1'
            n = max(int((feval(hi, env, 1) or 1) - (feval(lo, env, 1) or 1) + 1), 1)
            stack.append((no, n * (stack[-1][1] if stack else 1)))
            if live:
                loops.append(hi)
        elif ENDDO.match(t):
            if stack:
                stack.pop()
        elif stack:
            m = ELSEIF.match(t)
            if m and ifs:
                prev = ifs[-1]                       # an earlier branch known taken rules this one out
                ifs[-1] = False if prev is True else flag_cond(m.group(1), env)
                if False not in ifs[:-1] and prev is not True:
                    add(m.group(1))
            elif IFTHEN.match(t):
                c = IFTHEN.match(t).group(1)
                if live:
                    add(c)                           # the condition is evaluated, its reads count
                ifs.append(flag_cond(c, env))
            elif re.match(r'^else\s*$', tl) and ifs:
                ifs[-1] = None if ifs[-1] is None else not ifs[-1]
            elif re.match(r'^end\s*if\b', tl) and ifs:
                ifs.pop()
            elif live:
                if re.match(r'^if\s*\(', tl):        # one-line IF: drop the statement if a case flag rules it out
                    c = paren(t, t.index('('))
                    add(c)
                    if flag_cond(c, env) is not False:
                        add(t[t.index('(') + len(c) + 2:].strip())
                else:
                    add(t)
        if not stack and loops:
            break
    arrays = {}
    for (_, n), name, _, _ in {(loop,) + ref for loop, text in body for ref in element_refs(text)}:
        if src.word(rout, name) is not None:
            c = arrays.setdefault(name, [0, 0])
            c[0] += 1
            c[1] += n
    return {'routine': rout, 'trips': max([n for (_, n), _ in body] or [1]), 'arrays': arrays,
            'jdep': any(re.search(r'\b%s\b' % split_dim, subs(hi.lower())) for hi in loops)}


def amp_gemm_of(amp_dir, ext):
    """'sgemm' if the AMP source calls cublasSgemm, else 'dgemm'."""
    for f in glob.glob(os.path.join(amp_dir, '*')):
        if f.endswith(tuple(ext)) and re.search(r'\bcublasSgemm', open(f, errors='ignore').read(), re.I):
            return 'sgemm'
    return 'dgemm'


def grid_points(c, env):
    n = c.NBLOCKS
    for d in c.GRID_DIMS:
        n *= env[d]
    return n


def scan_fortran(c, kernels, amp_gemm):
    """Per-kernel rows from the Fortran sources."""
    ext, skip = c.SOURCE_EXT, tuple(s.lower() for s in c.SKIP_FILES)
    dp, sp = Source(c.DP_DIR, c.DP_REAL, ext, skip), Source(c.SP_DIR, c.SP_REAL, ext, skip)
    amp = Source(c.AMP_DIR, c.AMP_REAL, ext, skip)
    env = dict(dp.params, **c.PARAMS)
    env['nblocks'] = c.NBLOCKS
    amp_word = lambda r, n: amp.word(r, n) or dp.word(r, n)     # kinds as declared in the AMP source
    dev = dp.device_arrays(env)
    grid = grid_points(c, env)
    gemm_rho_amp = 0.5 if amp_gemm == 'sgemm' else 1.0

    rows = []
    for k in kernels:
        rg = region(dp, k, env, c.SPLIT_DIM)
        r = dict(kernel=k, mapped=int(bool(rg)), trips=0, jdep=1, refs_all=0, refs_cvt=0,
                 rho_SP=0.5, rho_AMP=gemm_rho_amp if k.startswith('cublas_') else 1.0, cvt_AMP=0, converted='-')
        if rg:
            r.update(trips=rg['trips'], jdep=int(rg['jdep']), refs_all=sum(v[0] for v in rg['arrays'].values()))
        if rg and rg['arrays']:
            rt = rg['routine']
            el = {}
            for n in rg['arrays']:
                d = dp.decl.get((rt, n)) or dp.decl.get(('module', n))
                el[n] = dev.get(n) or (dim_size(d[1], env) if d and d[1] else None) or grid
            base = sum(el[n] * dp.word(rt, n) for n in el)
            conv = sorted(n for n in el if amp_word(rt, n) == 4 and dp.word(rt, n) == 8)
            r.update(rho_SP=sum(el[n] * (sp.word(rt, n) or dp.word(rt, n)) for n in el) / base,
                     rho_AMP=sum(el[n] * amp_word(rt, n) for n in el) / base,
                     refs_cvt=sum(rg['arrays'][n][0] for n in conv),
                     cvt_AMP=sum(rg['arrays'][n][1] for n in conv),
                     converted=','.join(conv) or '-')
        rows.append(r)

    return rows


def scan_table(c, kernels):
    """Per-kernel rows from KERNEL_TABLE."""
    need(c.KERNEL_TABLE)
    _, t = read_header(c.KERNEL_TABLE)
    tab = {r[0]: r[1:] for r in t}
    missing = [k for k in kernels if k not in tab]
    if missing:
        sys.exit('%s has no row for: %s' % (c.KERNEL_TABLE, ', '.join(missing)))
    rows = []
    for k in kernels:
        v = tab[k]
        if len(v) < 4:
            sys.exit('%s: row %s needs jdep rho_SP rho_AMP cvt_AMP [trips]' % (c.KERNEL_TABLE, k))
        rows.append(dict(kernel=k, mapped=1, jdep=int(v[0]), rho_SP=float(v[1]), rho_AMP=float(v[2]),
                         cvt_AMP=float(v[3]), trips=int(float(v[4])) if len(v) > 4 else 0,
                         refs_all=0, refs_cvt=0, converted='-'))
    return rows


def write(c, split, rows, amp_gemm):
    with open(c.SCAN_OUT, 'w') as f:
        f.write('# MP-Estimator, source_scan: per-kernel byte ratios and conversions\n')
        f.write('# scan_mode = %s\n' % c.SCAN_MODE)
        f.write('# kernels_file = %s\n# split_file = %s\n' % (rel(c, c.PROFILE_OUT), rel(c, c.SPLIT_OUT)))
        f.write('# grid = %s\n# split_dim = %s\n# nblocks = %d\n'
                % (' '.join('%s=%s' % (d, c.PARAMS[d]) for d in c.GRID_DIMS), c.SPLIT_DIM, c.NBLOCKS))
        plane = c.NBLOCKS
        for d in c.GRID_DIMS:
            plane *= c.PARAMS[d] if d != c.SPLIT_DIM else 1
        f.write('# plane_points = %d\n# rk_stages = %d\n' % (plane, c.RK_STAGES))
        f.write('# NJ_split = %s\n# N64 = %d\n# N32 = %d\n# f = %s\n# nj_ghost = %s\n'
                % (split.get('NJ_split', '-'), split['N64'], split['N32'], split.get('f', '-'), split.get('nj_ghost', '-')))
        f.write('# amp_gemm = %s\n' % amp_gemm)
        f.write('# kernels = %d\n# unmapped = %s\n' % (len(rows), ','.join(r['kernel'] for r in rows if not r['mapped']) or '-'))
        f.write('# columns: kernel mapped jdep trips refs_all refs_cvt rho_SP rho_AMP sigma64 sigma32 rho_SMP '
                'cvt_AMP converted_arrays\n')
        for r in rows:
            f.write('%-36s %d %d %10d %5d %5d %.6f %.6f %.6f %.6f %.6f %.6e %s\n'
                    % (r['kernel'], r['mapped'], r['jdep'], r['trips'], r['refs_all'], r['refs_cvt'], r['rho_SP'],
                       r['rho_AMP'], r['sigma64'], r['sigma32'], r['rho_SMP'], r['cvt_AMP'], r['converted']))


def run(c):
    global EXPR_SUBS
    EXPR_SUBS = tuple(c.EXPR_SUBS)
    need(c.PROFILE_OUT, c.SPLIT_OUT)
    _, rows1 = read_header(c.PROFILE_OUT)
    kernels = [r[0] for r in rows1]
    m2, _ = read_header(c.SPLIT_OUT)
    split = {k: (float(v) if k == 'f' else int(v)) for k, v in m2.items() if k in ('NJ', 'NJ_split', 'N64', 'N32', 'nj_ghost', 'f')}
    if split['NJ'] != c.PARAMS[c.SPLIT_DIM]:
        sys.exit('the domain split is for NJ = %d but PARAMS[%r] = %d' % (split['NJ'], c.SPLIT_DIM, c.PARAMS[c.SPLIT_DIM]))
    if c.SCAN_MODE == 'fortran':
        need(c.DP_DIR, c.SP_DIR, c.AMP_DIR)
        if not (c.DP_DIR and c.AMP_DIR):
            sys.exit('fortran mode needs DP_DIR and AMP_DIR')
        amp_gemm = (c.AMP_GEMM or amp_gemm_of(c.AMP_DIR, c.SOURCE_EXT)).lower()
        rows = scan_fortran(c, kernels, amp_gemm)
    elif c.SCAN_MODE == 'table':
        amp_gemm = (c.AMP_GEMM or 'sgemm').lower()
        rows = scan_table(c, kernels)
    else:
        sys.exit("SCAN_MODE must be 'fortran' or 'table'")
    if amp_gemm not in ('sgemm', 'dgemm'):
        sys.exit('AMP_GEMM must be sgemm or dgemm, not %s' % amp_gemm)
    nj, n64, n32 = split['NJ'], split['N64'], split['N32']
    for r in rows:
        r['sigma64'], r['sigma32'] = (n64 / nj, n32 / nj) if r['jdep'] else (1.0, 1.0)
        r['rho_SMP'] = r['sigma64'] + r['sigma32'] * r['rho_SP']
    write(c, split, rows, amp_gemm)
    print('source scan (%s): %d kernels (%d unmapped), AMP GEMM %s -> %s'
          % (c.SCAN_MODE, len(rows), sum(1 - r['mapped'] for r in rows), amp_gemm, c.SCAN_OUT))
    unm = [r['kernel'] for r in rows if not r['mapped'] and not r['kernel'].startswith('cublas_')]
    if unm:
        print('  ! not found in the source (rho_SP 0.5, rho_AMP 1 assumed): ' + ', '.join(unm))
    return rows


if __name__ == '__main__':
    run(case_arg(__doc__))
