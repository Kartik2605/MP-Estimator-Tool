#!/usr/bin/env python3
"""MP-Estimator, kernel_profile: per-kernel numbers of the all-FP64 (DP) run, from Nsight Compute logs.

Reads the ncu log(s) of the DP run (BYTES_LOG: DRAM bytes + duration, AI_LOG: FP64 add/mul/fma and DMMA
counts), isolates one timed iteration and writes, for every kernel r:

    n_r    launches per iteration
    D_r    DRAM bytes per launch              (dram__bytes.sum)
    t_r    duration per launch, s             (gpu__time_duration.sum)
    F_r    FP64 FLOP per launch               (dadd + dmul + 2*dfma + F_tc)
    F_tc   FP64 tensor-core FLOP per launch   (DMMA warp instructions * FLOP per DMMA)
    t_mem  = D_r / (BW * eta)                 DRAM-bound part
    t_fp   = (F_r - F_tc) / P64 + F_tc / P64tc  FP64-arithmetic part
    t_lat  = t_r - max(t_mem, t_fp)  (>= 0)   latency / occupancy part
with eta = max over kernels longer than 0.5 ms of (D_r / t_r) / BW  (achievable fraction of the DRAM bandwidth)
and P64 = 2 * FP64 FMA/clk/SM * SMs * clock, P64tc = P64 * TC64[cc].

One timed iteration is found in one of two ways (estimator_cfg.py):
  marker mode  ITER_OUTSIDE (routines launched outside the timed loop, e.g. output/statistics) and
               ITER_STAGE_KERNEL (a routine launched exactly once per sub-step, RK_STAGES times per iteration):
               the iteration is the launches between two passes through the ITER_OUTSIDE routines.
  count mode   LOG_ITERATIONS = N: the log holds exactly N whole iterations; n_r = launches / N.
A routine name is the kernel name without its trailing _<number> (OpenACC kernels from NVHPC are
named <routine>_<source line>); other kernels (CUDA, libraries) are their own routine.

DMMA counts, whichever the log holds (the metric name depends on the architecture):
    sm__inst_executed_pipe_tensor_op_dmma.sum       A100, H100/H200 (8.0, 9.0)
    sm__inst_executed_pipe_tensor_subpipe_dmma.sum  B200 (10.0)
    sm__inst_executed_pipe_fp64_op_dmma.sum         RTX PRO Blackwell (12.0)
    'DMMA:' in sass__inst_executed_per_opcode       any GPU (--print-metric-instances details)
FLOP per DMMA = 2*m*n*k of the instruction shape in the kernel name ('tensor16x8x16' on sm90 cuBLAS,
'd884gemm' = m8n8k4 in CUTLASS), 512 (m8n8k4) when the name gives none. cuBLAS GEMMs are renamed
cublas_<tile>_<layout>. With DP_MEASURED_S set, every t_r is first scaled by DP_MEASURED_S / sum(n_r*t_r).

  python3 mpest/kernel_profile.py <case folder>

Profile commands (ncu text output; how to choose S and C: README, Step 1c):
  ncu --clock-control none --cache-control none --metrics dram__bytes.sum,gpu__time_duration.sum --launch-skip S --launch-count C ./dp_exe > bytes.log
  ncu --metrics sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum,\
sm__sass_thread_inst_executed_op_dfma_pred_on.sum[,<DMMA metric>] --launch-skip S --launch-count C ./dp_exe > ai.log
"""
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CC_RATE, TC64, case_arg, gpu_spec, need, rel  # noqa: E402

UNIT = {'byte': 1, 'Kbyte': 1e3, 'Mbyte': 1e6, 'Gbyte': 1e9, 'Tbyte': 1e12, 'nsecond': 1e-9,
        'usecond': 1e-6, 'msecond': 1e-3, 'second': 1, 'inst': 1,
        'ns': 1e-9, 'us': 1e-6, 'ms': 1e-3, 's': 1}  # newer ncu (e.g. 2024+) prints short time units
DMMA_KEYS = ('sm__inst_executed_pipe_tensor_op_dmma.sum', 'sm__inst_executed_pipe_tensor_subpipe_dmma.sum',
             'sm__inst_executed_pipe_fp64_op_dmma.sum')
DMMA_FLOP = 512                 # m8n8k4 DMMA: 8*8*4*2 FLOP per warp instruction (default shape)
FLOP_KEYS = {'sm__sass_thread_inst_executed_op_dadd_pred_on.sum': 1,
             'sm__sass_thread_inst_executed_op_dmul_pred_on.sum': 1,
             'sm__sass_thread_inst_executed_op_dfma_pred_on.sum': 2}


def kernel_name(raw):
    """(name, FLOP per DMMA): cuBLAS GEMMs -> cublas_<tile>_<layout>, other kernels as ncu prints them.
    Newer NVHPC names them <routine>_<line>_gpu, plus __red for the second launch of a reduction: both dropped."""
    raw = re.sub(r'(_\d+)_gpu(__red)?$', r'\1', raw)
    s = re.search(r'tensor(\d+)x(\d+)x(\d+)', raw) or re.search(r'd(\d)(\d)(\d)gemm', raw)
    flop = 2 * int(s.group(1)) * int(s.group(2)) * int(s.group(3)) if s else DMMA_FLOP
    g = re.search(r'gemm_(.+?)_align\d+', raw)            # CUTLASS: ..._d884gemm_32x32_16x5_nt_align1
    if g:
        return 'cublas_' + g.group(1), flop
    g = re.search(r'gemm_.*?_([nt][nt])_.*?tilesize(\d+x\d+x\d+)', raw)   # sm90_xmma_gemm_..._nn_n_tilesize64x128x32_...
    if g and 'cublas' in raw:
        return 'cublas_%s_%s' % (g.group(2), g.group(1)), flop
    return raw, flop


def parse_ncu(path):
    """(list of launches, each {'name': kernel, metric: value in base units}, set of CCs in the headers)."""
    ks, cur, prev, ccs = [], None, '', set()
    for line in open(path, errors='ignore'):
        joined, prev = prev + ' ' + line.strip(), line.strip()   # ncu wraps 'DMMA:' and its count onto two lines
        # any kernel header, incl. library ones: '  void cutlass::Kernel2<..._d884gemm_32x32_16x5_nt_align1>(T1::Params) (g)x(b)'
        m = re.match(r'^  (?:void )?(.+?)(?:\(.*\))? \(\d+, \d+, \d+\)x\(\d+, \d+, \d+\)', line)
        if m:
            name, flop = kernel_name(m.group(1).replace(' ', ''))
            cur = {'name': name, 'dmma_flop': flop}
            ks.append(cur)
            c = re.search(r'\bCC (\d+\.\d+)', line)
            if c:
                ccs.add(c.group(1))
            continue
        m = re.match(r'^\s+(\S+)\s+(\S+)\s+([\d,.]+)\s*$', line)
        if m and cur is not None and m.group(2) in UNIT:
            cur[m.group(1)] = float(m.group(3).replace(',', '')) * UNIT[m.group(2)]
        m = re.search(r'\bDMMA:\s*([\d,]+)', joined)       # per-opcode block, may wrap over lines
        if m and cur is not None:
            cur['dmma_op'] = float(m.group(1).replace(',', ''))
    if not ks:
        sys.exit('no kernel launches found in ' + path)
    return ks, ccs


def iteration_window(names, outside, stage_kernel, stages):
    """Kernel names of one timed iteration, or None.

    The iteration lies between two blocks of out-of-timer kernels; with one block, the part after it
    is joined to the part before it. Accepted only with exactly `stages` launches of stage_kernel.
    """
    routine = lambda n: n.rsplit('_', 1)[0]
    out = [routine(n) in outside for n in names]
    starts = [i for i in range(len(names)) if out[i] and (i == 0 or not out[i - 1])]
    ends = [i + 1 for i in range(len(names) - 1) if out[i] and not out[i + 1]]
    cands = [names[e:s] for e in ends for s in starts if s > e][:1]
    if starts and ends and ends[-1] > starts[-1]:
        cands.append(names[ends[-1]:] + names[:starts[0]])
    for c in cands:
        if sum(routine(n) == stage_kernel for n in c) == stages:
            return c
    return None


def dp_kernels(logs, outside, stage_kernel, stages, log_iterations=None):
    """kernel -> [n_r, D_r, t_r, F_r, F_tc], per-launch metrics averaged over every launch in every log.
    logs[0] is the bytes log: dram__bytes.sum is taken from it only (an AI log may hold bytes from
    another profile, e.g. with the L2 flushed)."""
    vals = collections.defaultdict(lambda: collections.defaultdict(list))
    window, ccs = None, set()
    for i, path in enumerate(logs):
        ks, c = parse_ncu(path)
        ccs |= c
        for k in ks:
            for key, v in k.items():
                if key != 'name' and (i == 0 or key != 'dram__bytes.sum'):
                    vals[k['name']][key].append(v)
        if i == 0:                       # the iteration is taken from the bytes log
            names = [k['name'] for k in ks]
            window = names if log_iterations else iteration_window(names, outside, stage_kernel, stages)
    if not window:
        sys.exit('no full timed iteration in the log(s): need %d %s launches between two passes through %s.\n'
                 'Raise ncu --launch-count.' % (stages, stage_kernel, '/'.join(sorted(outside))))
    mean = lambda n, key: sum(vals[n][key]) / len(vals[n][key]) if vals[n][key] else 0.0
    counts = collections.Counter(window)
    if log_iterations:
        odd = [n for n, c in counts.items() if c % log_iterations]
        if odd:
            sys.exit('LOG_ITERATIONS = %d does not divide the launch counts of %s: the log does not hold whole '
                     'iterations' % (log_iterations, ', '.join(odd[:5])))
        counts = {n: c // log_iterations for n, c in counts.items()}
        window = [n for n, c in counts.items() for _ in range(c)]
    out = {}
    for n, c in counts.items():
        if not vals[n]['gpu__time_duration.sum']:
            sys.exit('no gpu__time_duration.sum for %s: profile with the metrics in the docstring' % n)
        dmma = mean(n, 'dmma_op') or next((mean(n, k) for k in DMMA_KEYS if vals[n][k]), 0.0)
        tc = mean(n, 'dmma_flop') * dmma
        out[n] = [c, mean(n, 'dram__bytes.sum'), mean(n, 'gpu__time_duration.sum'),
                  sum(w * mean(n, key) for key, w in FLOP_KEYS.items()) + tc, tc]
    return out, window, ccs


def split(kern, bw, p64, p64tc):
    """Adds eta and the t_mem / t_fp / t_lat split of every kernel."""
    eta = min(1.0, max([D / t / bw for c, D, t, F, tc in kern.values() if t > 5e-4] or [0.9]))
    rows = []
    for n, (c, D, t, F, tc) in kern.items():
        t_mem = D / (bw * eta)
        t_fp = (F - tc) / p64 + tc / p64tc
        rows.append((n, c, D, t, F, t_mem, t_fp, max(0.0, t - max(t_mem, t_fp)), tc))
    return eta, sorted(rows, key=lambda r: -r[1] * r[3])


def scale_to_measured(kern, measured):
    """Scales every t_r so that sum(n_r*t_r) = measured; returns (ncu sum, scale)."""
    T = sum(c * t for c, D, t, F, tc in kern.values())
    s = measured / T
    for v in kern.values():
        v[2] *= s
    return T, s


def write(path, c, gpu, eta, rows, window, ncu=None):
    bw, sms, clk, cc = gpu
    p64 = 2 * CC_RATE[cc][0] * sms * clk * 1e9
    tot = lambda i: sum(r[1] * r[i] for r in rows)
    T = tot(3)
    with open(path, 'w') as f:
        f.write('# MP-Estimator, kernel_profile: per-kernel DP split of one timed iteration\n')
        f.write('# bytes_log = %s\n# ai_log = %s\n' % (rel(c, c.BYTES_LOG), rel(c, c.AI_LOG)))
        f.write('# gpu = %s\n# bw_GBps = %g\n# sms = %d\n# clock_GHz = %g\n# cc = %s\n'
                % (c.PROFILE_GPU, bw, sms, clk, cc))
        f.write('# p64_flops = %.6e\n# p64tc_flops = %.6e\n# eta = %.6f\n' % (p64, p64 * TC64.get(cc, 1), eta))
        if ncu:
            f.write('# dp_measured_s = %.6e\n# T_DP_ncu_s = %.6e\n# time_scale = %.6f\n' % (c.DP_MEASURED_S, ncu[0], ncu[1]))
        f.write('# rk_stages = %d\n# kernels = %d\n# launches_per_iter = %d\n' % (c.RK_STAGES, len(rows), len(window)))
        f.write('# T_DP_s = %.6e\n# t_mem_sum_s = %.6e\n# t_fp_sum_s = %.6e\n# t_lat_sum_s = %.6e\n'
                % (T, tot(5), tot(6), tot(7)))
        f.write('# AI_iter = %.4f\n# beta_iter = %.4f\n' % (tot(4) / tot(2) if tot(2) else 0, tot(5) / T))
        f.write('# columns: kernel n_r D_r_B t_r_s F_r_FLOP t_mem_s t_fp_s t_lat_s AI beta F_tc_FLOP\n')
        for n, cnt, D, t, F, tm, tf, tl, tc in rows:
            f.write('%-36s %4d %.6e %.6e %.6e %.6e %.6e %.6e %8.4f %6.4f %.6e\n'
                    % (n, cnt, D, t, F, tm, tf, tl, F / D if D else 0.0, tm / t if t else 0.0, tc))
    return T


def run(c):
    gpu = gpu_spec(c.PROFILE_GPU, c.CUSTOM_PROFILE_GPU)
    need(c.BYTES_LOG, c.AI_LOG)
    if not c.LOG_ITERATIONS and not (c.ITER_OUTSIDE and c.ITER_STAGE_KERNEL):
        sys.exit('set ITER_OUTSIDE and ITER_STAGE_KERNEL (marker mode) or LOG_ITERATIONS (count mode)')
    outside = {r.strip() for r in (c.ITER_OUTSIDE or '').split(',') if r.strip()}
    kern, window, ccs = dp_kernels([p for p in (c.BYTES_LOG, c.AI_LOG) if p], outside,
                                   c.ITER_STAGE_KERNEL, c.RK_STAGES, c.LOG_ITERATIONS)
    if ccs and ccs != {gpu[3]}:
        sys.exit('PROFILE_GPU %s has CC %s but the ncu log(s) were taken on CC %s: set PROFILE_GPU to the GPU '
                 'the logs were taken on' % (c.PROFILE_GPU, gpu[3], '/'.join(sorted(ccs))))
    ncu = scale_to_measured(kern, c.DP_MEASURED_S) if c.DP_MEASURED_S else None
    p64 = 2 * CC_RATE[gpu[3]][0] * gpu[1] * gpu[2] * 1e9
    eta, rows = split(kern, gpu[0] * 1e9, p64, p64 * TC64.get(gpu[3], 1))
    T = write(c.PROFILE_OUT, c, gpu, eta, rows, window, ncu)
    print('kernel profile: %d kernels, %d launches/iter, T_DP = %.4f s, eta = %.3f -> %s'
          % (len(rows), len(window), T, eta, c.PROFILE_OUT))
    if ncu:
        print('  t_r scaled by %.4f: ncu sum %.4f s -> measured %.4f s' % (ncu[1], ncu[0], c.DP_MEASURED_S))
    if not any(r[4] for r in rows):
        print('  ! no FP64 add/mul/fma counts in the log(s): t_fp = 0 (set AI_LOG)')
    return T, eta, rows, window


if __name__ == '__main__':
    run(case_arg(__doc__))
