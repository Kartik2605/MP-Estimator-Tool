"""MP-Estimator, shared parts: GPU table, case config, step-file reader.

Every step reads one case config, estimator_cfg.py (a Python file of UPPER_CASE assignments).
Keys left out take the defaults in DEFAULTS below; relative paths are taken from the config's folder.
"""
import os
import runpy
import sys

# ======================================= GPUs =======================================
# Per SM per clock, by compute capability (CUDA C++ Programming Guide, arithmetic-instruction throughput):
#   (FP64 FMA, FP32 FMA, conversions to/from FP64, max resident threads per SM)
CC_RATE = {'7.0': (32, 64, 16, 2048), '7.5': (2, 64, 2, 1024), '8.0': (32, 64, 16, 2048),
           '8.6': (2, 128, 2, 1536), '8.9': (2, 128, 2, 1536), '9.0': (64, 128, 16, 2048),
           '10.0': (64, 128, 16, 2048), '12.0': (2, 128, 2, 1536)}
# FP64 tensor-core (DMMA) rate / FP64 FMA rate; 1 where DMMA runs at the FP64 rate or on the FP64 units.
TC64 = {'8.0': 2, '9.0': 2}
# name: (DRAM GB/s, SMs, boost GHz, compute capability, memory GiB). Add your GPU here, or use 'custom'.
GPUS = {
    'V100-PCIe-32GB': (900, 80, 1.38, '7.0', 32),
    'V100-SXM2-32GB': (900, 80, 1.53, '7.0', 32),
    'A100-40GB-PCIe': (1555, 108, 1.41, '8.0', 40),
    'A100-80GB-PCIe': (1935, 108, 1.41, '8.0', 80),
    'A100-80GB-SXM':  (2039, 108, 1.41, '8.0', 80),
    'H100-PCIe':      (2000, 114, 1.755, '9.0', 80),
    'H100-SXM':       (3350, 132, 1.98, '9.0', 80),
    'H200-SXM5-141GB': (4800, 132, 1.98, '9.0', 141),
    'B200-SXM6-180GB': (8000, 148, 1.965, '10.0', 180),
    'RTX6000-Ada':    (960, 142, 2.505, '8.9', 48),
    'L40S':           (864, 142, 2.52, '8.9', 48),
    'RTX-A6000':      (768, 84, 1.80, '8.6', 48),
    'RTXPRO6000-Blackwell-Server': (1597, 188, 2.617, '12.0', 96),
}

# ===================================== CASE CONFIG ===================================
DEFAULTS = dict(
    # --- general ---
    CASE_NAME='case',         # label used in output file names
    PROFILE_GPU=None,         # GPU the ncu logs were taken on: a name from GPUS, or 'custom'
    TARGET_GPU=None,          # GPU to predict for; None -> PROFILE_GPU
    CUSTOM_PROFILE_GPU=dict(bw=None, sms=None, clock=None, cc=None, mem=None),  # GB/s, count, GHz, '8.0', GiB
    CUSTOM_TARGET_GPU=dict(bw=None, sms=None, clock=None, cc=None, mem=None),
    OUTPUT_DIR='results',
    PARAMS={},                # case parameters: grid sizes, flags, ... (names as in the source code)
    GRID_DIMS=None,           # names in PARAMS of the grid sizes, e.g. ('nx', 'ny', 'nz')
    SPLIT_DIM=None,           # name in PARAMS of the grid size along the SMP split, e.g. 'ny'
    NBLOCKS=1,                # grid blocks (multi-block grids); every block has the GRID_DIMS sizes
    RK_STAGES=1,              # sub-steps (e.g. Runge-Kutta stages) per iteration
    # --- step 1: ncu logs of the all-FP64 (DP) run ---
    BYTES_LOG=None,           # ncu log: dram__bytes.sum, gpu__time_duration.sum
    AI_LOG=None,              # ncu log: FP64 dadd/dmul/dfma (+ DMMA) counts; None if not profiled
    ITER_OUTSIDE=None,        # comma list of routines launched outside the timed iteration (marker mode)
    ITER_STAGE_KERNEL=None,   # routine launched exactly once per sub-step (marker mode)
    LOG_ITERATIONS=None,      # count mode: the log holds exactly this many whole iterations
    DP_MEASURED_S=None,       # measured DP time per iteration, s; None -> ncu durations as they are
    # --- step 2: SMP split ---
    SPLIT_FILE=None,          # indicator file; None -> NJ_SPLIT with NJ = PARAMS[SPLIT_DIM]
    SPLIT_FORMAT='text',      # 'text' (two columns: plane, max indicator) or 'fortran' (unformatted 3D field)
    SPLIT_CUTOFF=None,        # planes whose max indicator is below this go to FP32
    NJ_SPLIT=None,            # fixed split plane (overrides SPLIT_CUTOFF)
    NJ_GHOST=3,               # ghost planes on each side of the split
    # --- step 3: what each kernel touches ---
    SCAN_MODE='fortran',      # 'fortran' (scan OpenACC Fortran source) or 'table' (KERNEL_TABLE + MEMORY_MIB)
    DP_DIR=None,              # DP source folder
    DP_REAL=8,                # bytes of default `real` in the DP build (8 with -r8)
    SP_DIR=None,              # SP source folder; None -> DP_DIR
    SP_REAL=4,                # bytes of default `real` in the SP build
    AMP_DIR=None,             # AMP source folder (some arrays declared real(4))
    AMP_REAL=8,
    AMP_GEMM=None,            # 'sgemm' or 'dgemm' for AMP cuBLAS calls; None -> detected from the AMP source
    SMP_FP64_DIR=None,        # SMP source of the FP64 sub-domain
    SMP_FP32_DIR=None,        # SMP source of the FP32 sub-domain
    SMP_FP64_PREFIX='',       # routine-name prefix in the SMP FP64 source ('' if none)
    SMP_FP32_PREFIX='',
    SOURCE_EXT=('.F90', '.f90'),
    SKIP_FILES=(),            # substrings of file names to ignore (old copies, ...)
    EXPR_SUBS=(),             # (regex, replacement) applied to bounds/conditions before they are evaluated
    KERNEL_TABLE=None,        # table mode: per-kernel file (see README)
    MEMORY_MIB=None,          # table mode: {'DP': (persistent, transient), 'SP': ..., 'AMP': ..., 'SMP': ...}
    # --- step 4 ---
    NSTEPS=None,              # iterations for wall time; None -> no wall time
    DP_PEAK_MEM_MIB=None,     # measured DP peak GPU memory, MiB; None -> CTX_MIB
    CTX_MIB=1600,             # CUDA/OpenACC context + runtime pools, MiB
    HALO_VARS=5,              # variables exchanged across the SMP split per ghost point
    HALO_BYTES=8 + 4,         # bytes per exchanged value (one FP64 and one FP32 copy)
    T_LAUNCH=5e-6,            # s, kernel launch latency
)
PATH_KEYS = ('BYTES_LOG', 'AI_LOG', 'SPLIT_FILE', 'DP_DIR', 'SP_DIR', 'AMP_DIR', 'SMP_FP64_DIR', 'SMP_FP32_DIR',
             'KERNEL_TABLE', 'OUTPUT_DIR')
CFG_NAME = 'estimator_cfg.py'


class Cfg(dict):
    __getattr__ = dict.__getitem__


def load_cfg(case, mkdir=True):
    """Case folder or config file -> Cfg with defaults filled in, paths absolute, output names set."""
    path = os.path.join(case, CFG_NAME) if os.path.isdir(case) else case
    if not os.path.isfile(path):
        sys.exit('no %s in %s' % (CFG_NAME, case))
    user = {k: v for k, v in runpy.run_path(path).items() if k.isupper()}
    unknown = sorted(set(user) - set(DEFAULTS))
    if unknown:
        sys.exit('%s: unknown keys %s (valid keys: mpest/common.py DEFAULTS)' % (path, ', '.join(unknown)))
    c = Cfg(DEFAULTS, **user)
    c['CASE_DIR'] = os.path.dirname(os.path.abspath(path))
    for k in PATH_KEYS:
        if c[k]:
            c[k] = os.path.normpath(os.path.join(c.CASE_DIR, c[k]))
    c['SP_DIR'] = c.SP_DIR or c.DP_DIR
    c['TARGET_GPU'] = c.TARGET_GPU or c.PROFILE_GPU
    c['PARAMS'] = {k.lower(): v for k, v in c.PARAMS.items()}
    for k in ('PROFILE_GPU', 'BYTES_LOG', 'GRID_DIMS', 'SPLIT_DIM'):
        if not c[k]:
            sys.exit('%s: set %s' % (path, k))
    c['GRID_DIMS'] = tuple(d.lower() for d in c.GRID_DIMS)
    c['SPLIT_DIM'] = c.SPLIT_DIM.lower()
    missing = [d for d in c.GRID_DIMS if d not in c.PARAMS]
    if missing or c.SPLIT_DIM not in c.GRID_DIMS:
        sys.exit('%s: PARAMS needs the GRID_DIMS %s, and SPLIT_DIM must be one of them' % (path, ', '.join(c.GRID_DIMS)))
    n = c.CASE_NAME
    tgt = '' if c.TARGET_GPU == c.PROFILE_GPU else '_to_' + c.TARGET_GPU
    for k, name in (('STEP1_FILE', n + '_step1_kernels.txt'), ('STEP2_FILE', n + '_step2_split.txt'),
                    ('STEP3_FILE', n + '_step3_scan.txt'), ('ESTIMATE_FILE', '%s_%s%s_estimate.txt' % (n, c.PROFILE_GPU, tgt))):
        c[k] = os.path.join(c.OUTPUT_DIR, name)
    if mkdir:
        os.makedirs(c.OUTPUT_DIR, exist_ok=True)
    return c


def gpu_spec(name, custom):
    """(bw GB/s, SMs, clock GHz, cc, mem GiB) of a GPU from GPUS, or of the custom dict."""
    if name == 'custom':
        if None in (custom['bw'], custom['sms'], custom['clock'], custom['cc']):
            sys.exit('custom GPU needs bw, sms, clock and cc')
        g = (custom['bw'], custom['sms'], custom['clock'], str(custom['cc']), custom['mem'] or 0)
    elif name in GPUS:
        g = GPUS[name]
    else:
        sys.exit('unknown GPU %s; choose from: %s, custom' % (name, ', '.join(GPUS)))
    if g[3] not in CC_RATE:
        sys.exit('%s: unknown compute capability %s; add it to CC_RATE (known: %s)' % (name, g[3], ', '.join(CC_RATE)))
    return g


def read_header(path):
    """'# key = value' lines -> dict ('# columns:' -> 'columns'); other non-comment lines -> split rows."""
    meta, rows = {}, []
    for line in open(path):
        if line.startswith('# columns:'):
            meta['columns'] = line.split(':', 1)[1].strip()
        elif line.startswith('#'):
            if ' = ' in line:
                k, v = line[1:].split(' = ', 1)
                meta[k.strip()] = v.strip()
        elif line.strip():
            rows.append(line.split())
    return meta, rows


def rel(c, p):
    """Path as written in output headers: relative to the case folder."""
    return os.path.relpath(p, c.CASE_DIR) if p else '-'


def need(*paths):
    for p in paths:
        if p and not os.path.exists(p):
            sys.exit('not found: %s  (check estimator_cfg.py)' % p)


def case_arg(doc):
    """The case folder (or config file) from the command line, default: current folder."""
    import argparse
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case', nargs='?', default='.', help='case folder with estimator_cfg.py, or a config file')
    return load_cfg(ap.parse_args().case)
