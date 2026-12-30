#!/usr/bin/env python3
"""MP-Estimator, estimate: time and speed-up of DP, SP, AMP and SMP on a target GPU.

Strategies: DP all FP64; SP all FP32; AMP FP64 arithmetic with some arrays stored in FP32 (conversions on
load/store); SMP FP64 in planes 1..NJ_split, FP32 in the rest, the two sub-domains running concurrently.
Inputs: kernel_profile (n_r, D_r, t_r, F_r of every DP kernel), domain_split (N64, N32), source_scan (rho, sigma, trips,
conversions), the GPU the ncu logs were taken on and the target GPU.

GPU rates (CUDA C++ Programming Guide: per-SM throughput by compute capability):
    P64 = 2*FMA64*SMs*clock   P32 = 2*FMA32*SMs*clock   C = cvt64*SMs*clock   Theta = threads/SM * SMs
Read from kernel_profile (profile GPU, ref): BW_ref, SMs*clock, eta, and for every kernel
    n_r, D_r, t_r, F_r,  t_mem = D_r/(BW_ref*eta),  t_lat = t_r - max(t_mem, F_r/P64_ref)
PROFILE_GPU here must be the GPU kernel_profile was run for, otherwise the script stops.
Kernel time on the target GPU (tgt), share sigma, byte ratio rho, latency scale k = (SMs*clk)_ref/(SMs*clk)_tgt:
    mem = sigma*rho*D_r/(BW_tgt*eta)   ar = sigma*((F_r - F_tc)/P_tgt + F_tc/Ptc_tgt)   lat = sigma*t_lat*k (+ sigma*cvt/C_tgt for AMP)
    cuBLAS GEMMs (compute-bound): lat = t_lat * ar / t_fp, i.e. the GEMM keeps its profiled efficiency
    DP : max(mem, ar) + lat                       rho = 1,       P = P64
    SP : max(mem, ar) + lat                       rho = rho_SP,  P = P32
    AMP: max(mem, ar) + lat + cvt/C               rho = rho_AMP, P = P64
    Ptc = P64*TC64[cc] for FP64 (DMMA GEMMs), = P32 for FP32 (SGEMM); AMP GEMMs (cublas_*) use P32 if
         the AMP source calls SGEMM, P64/Ptc if DGEMM (amp_gemm from source_scan)
    SMP: max(mem64 + mem32, ar64 + ar32) + [max(lat64, lat32) if trips*(s64+s32) <= Theta else lat64 + lat32]
         FP64 part: sigma64, rho 1, P64;  FP32 part: sigma32, rho_SP, P32
Iteration:  T_s = max(sum_r n_r*t_r,s, launches*t_launch);  SMP adds stages*(2*t_launch + B_ghost/(BW_tgt*eta))
            B_ghost = 2*plane_points*NJ_ghost*HALO_VARS*HALO_BYTES;  speed-up S_s = T_DP/T_s;  wall = T_s*nsteps

  python3 mpest/estimate.py <case folder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CC_RATE, TC64, case_arg, gpu_spec, need, read_header, rel  # noqa: E402

STRATS = ('DP', 'SP', 'AMP', 'SMP')


class Gpu:
    def __init__(self, name, bw, sms, clock, cc):
        if cc not in CC_RATE:
            sys.exit('%s: unknown compute capability %s; known: %s' % (name, cc, ', '.join(CC_RATE)))
        f64, f32, cvt, thr = CC_RATE[cc]
        self.name, self.bw_gbs, self.sms, self.clock, self.cc = name, bw, sms, clock, cc
        clk = clock * 1e9
        self.bw = bw * 1e9
        self.p64 = 2 * f64 * sms * clk
        self.p32 = 2 * f32 * sms * clk
        self.p64tc = self.p64 * TC64.get(cc, 1)
        self.cvt = cvt * sms * clk
        self.theta = thr * sms
        self.lat = sms * clk          # latency-bound work scales with SMs * clock


def gpu_from(name, custom):
    return Gpu(name, *gpu_spec(name, custom))


def load(kernels, split, scan):
    """Output files -> kernel table and case/split values."""
    m1, r1 = read_header(kernels)
    m2, _ = read_header(split)
    m3, r3 = read_header(scan)
    c1 = m1['columns'].split()
    k1 = {}
    for r in r1:                         # n_r, D_r, t_r, F_r and the profile-GPU split, as kernel_profile wrote them
        v = dict(zip(c1, r))
        k1[r[0]] = dict(n=int(v['n_r']), D=float(v['D_r_B']), t=float(v['t_r_s']), F=float(v['F_r_FLOP']), Ftc=float(v.get('F_tc_FLOP', 0)),
                        t_mem=float(v['t_mem_s']), t_fp=float(v['t_fp_s']), t_lat=float(v['t_lat_s']))
    cols = m3['columns'].split()[1:]
    k3 = {r[0]: dict(zip(cols, r[1:])) for r in r3}
    missing = sorted(set(k1) - set(k3))
    if missing:
        sys.exit('the source scan has no row for %s: rerun source_scan.py' % ', '.join(missing))
    for key in ('N64', 'N32'):
        if m3.get(key) != m2.get(key):
            sys.exit('the domain split and the source scan disagree on %s (%s vs %s): rerun source_scan.py'
                     % (key, m2.get(key), m3.get(key)))
    kern = {}
    for n, v in k1.items():
        s = k3[n]
        kern[n] = dict(v, trips=int(s['trips']), rho_SP=float(s['rho_SP']),
                       rho_AMP=float(s['rho_AMP']), sigma64=float(s['sigma64']), sigma32=float(s['sigma32']),
                       cvt=float(s['cvt_AMP']))
    case = dict(plane_points=int(m3['plane_points']), stages=int(m3['rk_stages']),
                nj_split=int(m2['NJ_split']), n64=int(m2['N64']), n32=int(m2['N32']), nj=int(m2['NJ']),
                f=float(m2['f']), ghost=int(m2['nj_ghost']), amp_gemm=m3.get('amp_gemm', 'sgemm'))
    return m1, kern, case


def check_profile_gpu(m1, ref):
    """kernel_profile split the kernel times for its GPU; PROFILE_GPU here must be that GPU (name and specs)."""
    got = (float(m1['bw_GBps']), int(m1['sms']), float(m1['clock_GHz']), m1['cc'])
    want = (float(ref.bw_gbs), ref.sms, float(ref.clock), ref.cc)
    if m1.get('gpu') != ref.name or got != want:
        sys.exit('PROFILE_GPU is %s %s but kernel_profile.py was run for %s %s.\n'
                 'Set PROFILE_GPU to the GPU the ncu logs were taken on (or rerun kernel_profile.py for it).'
                 % (ref.name, want, m1.get('gpu'), got))


def profile_from_kernels(m1):
    """Profile-GPU values exactly as kernel_profile recorded them (its BW and SMs*clock are what estimate uses)."""
    return Gpu(m1['gpu'], float(m1['bw_GBps']), int(m1['sms']), float(m1['clock_GHz']), m1['cc'])


def gpu_warning(ref, tgt):
    """Message when the prediction crosses GPUs (latency scaling and cache size are then not measured)."""
    if (ref.name, ref.bw_gbs, ref.sms, ref.clock, ref.cc) == (tgt.name, tgt.bw_gbs, tgt.sms, tgt.clock, tgt.cc):
        return None
    return ('estimated values will have high error since target GPU (%s) is not the same as profile GPU (%s); '
            'for best accuracy run the DP ncu profile on the target GPU' % (tgt.name, ref.name))


def predict(kern, case, eta, ref, tgt, c):
    """eta and each kernel's t_mem / t_lat come from kernel_profile (profile GPU); everything else is for tgt."""
    scale = ref.lat / tgt.lat
    tot = dict.fromkeys(STRATS, 0.0)
    rows = []
    for name, k in kern.items():
        gemm = name.startswith('cublas_') and k['t_fp'] > 0

        def part(rho, sigma, p, cvt=0.0, ptc=None):
            ar = sigma * ((k['F'] - k['Ftc']) / p + k['Ftc'] / (ptc or p))
            # cuBLAS GEMMs are compute-bound: their residual is tile/wave inefficiency, so it scales with the
            # arithmetic time (factor 1 for DP on the profile GPU); other kernels keep it as latency
            lat = k['t_lat'] * ar / k['t_fp'] if gemm else sigma * k['t_lat'] * scale
            # DRAM part rescaled from the profile GPU: t_mem * BW_ref / BW_tgt (eta is the same fraction)
            return sigma * rho * k['t_mem'] * ref.bw / tgt.bw, ar, lat + sigma * cvt / tgt.cvt

        per = {}
        # AMP GEMMs: SGEMM (FP32 peak) or DGEMM as source_scan found in the AMP source
        p_amp = tgt.p32 if name.startswith('cublas_') and case['amp_gemm'] == 'sgemm' else tgt.p64
        for s, rho, p, cvt, ptc in (('DP', 1.0, tgt.p64, 0.0, tgt.p64tc), ('SP', k['rho_SP'], tgt.p32, 0.0, tgt.p32),
                                    ('AMP', k['rho_AMP'], p_amp, k['cvt'], p_amp if p_amp == tgt.p32 else tgt.p64tc)):
            m, a, l = part(rho, 1.0, p, cvt, ptc)
            per[s] = max(m, a) + l
        m64, a64, l64 = part(1.0, k['sigma64'], tgt.p64, ptc=tgt.p64tc)
        m32, a32, l32 = part(k['rho_SP'], k['sigma32'], tgt.p32)
        fits = 0 < k['trips'] * (k['sigma64'] + k['sigma32']) <= tgt.theta     # trips = 0: unknown, no overlap
        per['SMP'] = max(m64 + m32, a64 + a32) + (max(l64, l32) if fits else l64 + l32)
        for s in STRATS:
            tot[s] += k['n'] * per[s]
        rows.append((name, k['n'], k['t'], per, bool(fits)))

    launches = sum(k['n'] for k in kern.values())
    ghost = 2 * case['plane_points'] * case['ghost'] * c.HALO_VARS * c.HALO_BYTES
    smp_extra = case['stages'] * (2 * c.T_LAUNCH + ghost / (tgt.bw * eta))
    tot['SMP'] += smp_extra
    for s in STRATS:
        tot[s] = max(tot[s], (2 if s == 'SMP' else 1) * launches * c.T_LAUNCH)

    return dict(eta=eta, scale=scale, tot=tot, rows=sorted(rows, key=lambda r: -r[1] * r[2]), launches=launches,
                ghost=ghost, smp_extra=smp_extra)


def write(path, c, ref, tgt, case, res, nsteps):
    tot = res['tot']
    with open(path, 'w') as f:
        f.write('# MP-Estimator, estimate: predicted time and speed-up per strategy\n')
        warn = gpu_warning(ref, tgt)
        if warn:
            f.write('# WARNING = %s\n' % warn)
        f.write('# kernels_file = %s\n# split_file = %s\n# scan_file = %s\n' % (rel(c, c.PROFILE_OUT), rel(c, c.SPLIT_OUT), rel(c, c.SCAN_OUT)))
        f.write('# profile_gpu = %s   (from the kernel profile: bw_GBps %g, sms %d, clock_GHz %g, cc %s, eta, t_mem, t_lat)\n'
                % (ref.name, ref.bw_gbs, ref.sms, ref.clock, ref.cc))
        g = tgt
        f.write('# target_gpu = %s\n# target_bw_GBps = %g\n# target_sms = %d\n# target_clock_GHz = %g\n'
                '# target_cc = %s\n# target_P64_flops = %.4e\n# target_P32_flops = %.4e\n'
                '# target_C_cvt_per_s = %.4e\n# target_theta_threads = %d\n'
                % (g.name, g.bw_gbs, g.sms, g.clock, g.cc, g.p64, g.p32, g.cvt, g.theta))
        f.write('# eta = %.6f   (from the kernel profile)\n# latency_scale = %.6f\n# launches_per_iter = %d\n'
                % (res['eta'], res['scale'], res['launches']))
        f.write('# NJ_split = %d\n# N64 = %d\n# N32 = %d\n# f = %.6f\n# nj_ghost = %d\n# rk_stages = %d\n'
                % (case['nj_split'], case['n64'], case['n32'], case['f'], case['ghost'], case['stages']))
        f.write('# smp_ghost_bytes_per_stage = %.4e\n# smp_overhead_s = %.4e\n' % (res['ghost'], res['smp_extra']))
        f.write('# nsteps = %s\n' % (nsteps or '-'))
        f.write('# columns: strategy T_s speedup wall_h\n')
        for s in STRATS:
            f.write('%-4s %.6e %7.4f %10s\n'
                    % (s, tot[s], tot['DP'] / tot[s], '%.3f' % (tot[s] * nsteps / 3600) if nsteps else '-'))
        f.write('\n# per-kernel time per launch on the target GPU, s (sorted by DP time per iteration)\n')
        f.write('# kernel_columns: kernel n_r t_DP_profile t_DP t_SP t_AMP t_SMP smp_overlap\n')
        for name, n, t, per, fits in res['rows']:
            f.write('#K %-36s %4d %.4e %.4e %.4e %.4e %.4e %d\n'
                    % (name, n, t, per['DP'], per['SP'], per['AMP'], per['SMP'], fits))


def run(c):
    need(c.PROFILE_OUT, c.SPLIT_OUT, c.SCAN_OUT)
    tgt = gpu_from(c.TARGET_GPU, c.CUSTOM_TARGET_GPU)
    m1, kern, case = load(c.PROFILE_OUT, c.SPLIT_OUT, c.SCAN_OUT)
    check_profile_gpu(m1, gpu_from(c.PROFILE_GPU, c.CUSTOM_PROFILE_GPU))
    ref = profile_from_kernels(m1)
    res = predict(kern, case, float(m1['eta']), ref, tgt, c)
    nsteps = c.NSTEPS
    out = c.ESTIMATE_OUT
    write(out, c, ref, tgt, case, res, nsteps)

    tot = res['tot']
    warn = gpu_warning(ref, tgt)
    if warn:
        print('WARNING: ' + warn)
    print('estimate: %s -> %s | NJ_split %d, f = %.3f | eta %.3f'
          % (ref.name, tgt.name, case['nj_split'], case['f'], res['eta']))
    print('%-4s %10s %9s %11s' % ('', 's/iter', 'speed-up', 'wall h'))
    for s in STRATS:
        print('%-4s %10.4f %8.2fx %11s' % (s, tot[s], tot['DP'] / tot[s],
                                           '%.2f' % (tot[s] * nsteps / 3600) if nsteps else '-'))
    print('-> ' + out)
    return res


if __name__ == '__main__':
    run(case_arg(__doc__))
