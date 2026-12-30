# MP-Estimator

Estimates the **time per iteration and speed-up of mixed precision** for a GPU solver **before you implement it**.
It needs one Nsight Compute profile of the FP64 solver and a static analysis of its source code.

| strategy | name in the output | meaning |
|---|---|---|
| **FP64** | `DP` | everything in FP64: the profiled baseline |
| **FP32** | `SP` | everything in FP32 |
| **AMP** | `AMP` | arithmetic mixed precision: selected arrays are stored in FP32, the arithmetic stays in FP64 |
| **SMP** | `SMP` | spatial mixed precision: one block of the domain runs in FP64 and the rest in FP32, concurrently on the same GPU |

The estimate is a screening tool. It tells you whether significant savings are possible for your combination of
solver, problem and GPU. Confirm any saving it predicts by measurement.

Requirements: Python ≥ 3.8 (standard library only) for the estimator; an NVIDIA GPU with Nsight Compute (`ncu`) for the profile.

## Contents

- [Quick start](#quick-start)
- [The channel-flow case](#the-channel-flow-case): the solver, how to run it, and the DNS reference data
- [The framework](#the-framework): the six steps, with what to do in each
- [Config reference](#config-reference), [limits](#limits), [files](#files)

## Quick start

`channel/` is a small GPU solver to try the estimator on. You need an NVIDIA GPU, the NVIDIA HPC SDK (`nvfortran`, `ncu`,
`nsys`) and permission to read the GPU counters (the script asks for `sudo` if needed). For an RTX 6000 Ada:

```bash
cd channel
make GPU=cc89                        # V100: cc70, A100: cc80, H100/H200: cc90
bash profile_gpu.sh RTX6000-Ada      # launches per step, I and beta
bash measure_time.sh RTX6000-Ada     # measured time per step of FP64, FP32, AMP and SMP
```

Then [find the SMP split](#find-the-smp-split) and [run the estimator](#estimate-and-compare-the-times).

**For your own solver:**

1. Run the case in FP32. If FP32 is accurate enough, stop here ([below](#before-you-start-is-fp32-enough)).
2. Profile the FP64 build with `ncu` ([Step 1c](#1c-roofline-profile-of-the-fp64-solver)).
3. Copy `channel/estimator_cfg.py` into a new case folder and edit it ([config reference](#config-reference)).
4. Run `python3 mpest/run.py <case folder>`.

---

## The channel-flow case

Turbulent flow over a wall, 3D and compressible, in OpenACC Fortran. No mesh file is needed.

| | |
|---|---|
| domain | 2π × 1 × π (streamwise, wall-normal, spanwise), in channel half-heights |
| boundaries | no-slip isothermal wall at the bottom, symmetry plane at the top (half a channel), periodic in the other two directions |
| flow | Mach 0.3, bulk Reynolds number 2800, friction Reynolds number about 180, driven by a constant force |
| method | second-order finite volume, three-stage Runge–Kutta |
| default grid | 256³ cells, uniform along the wall and stretched towards it. FP64 needs about 6.5 GB of GPU memory |

| folder in `channel/` | what it is |
|---|---|
| `SP_DP/` | one source for FP64 and FP32: compiled with `-r8` it is FP64, without it FP32 |
| `AMP/` | conservative variables, right-hand side, fluxes and velocity gradients declared `real(4)`, the rest FP64. Only `channel_fields.F90` differs from `SP_DP/` |
| `SMP/FP64/` | the planes next to the wall, `j = 1 .. nj_split`, in FP64 |
| `SMP/FP32/` | the other planes, in FP32 |
| `SMP/` | main program, grid, and the exchange between the two parts |
| `reference/` | DNS data to check the flow against |

**How SMP works:** both parts run at the same time on one GPU, on two OpenACC queues. Once per Runge–Kutta stage they
wait for each other and swap one layer of cells, converted to the precision of the receiver.

### Compile

`make GPU=cc89` builds all four programs: `channel_fp64`, `channel_fp32`, `channel_amp` and `channel_smp`. For only one, name it:
`make smp GPU=cc89`. Compile again on each GPU type. Grid and number of steps are in `input.nml`.

### Profile

```bash
bash profile_gpu.sh RTX6000-Ada      # V100: V100-PCIe-32GB or V100-SXM2-32GB
```

Start it as a normal user. It calls `sudo` for `ncu` only if the counters are restricted, so the logs stay yours. If `ncu` or
`nsys` is not in your `PATH`, or to pick a GPU:

```bash
CUDA_VISIBLE_DEVICES=1 NCU=/usr/local/cuda-12.6/bin/ncu NSYS=/usr/local/cuda-12.6/bin/nsys bash profile_gpu.sh RTX6000-Ada
```

**Output, in `results/logs/<GPU>/`:**

- `gpu.txt`: GPU name, driver version, maximum clock and `ncu` version.
- `launch_summary.txt`: kernel launches per time step, from two short `nsys` runs, and the window of launches used for `ncu`.
- `dp_ai.log`: `ncu` log with the FP64 additions, multiplications and fused multiply-adds of every launch. The estimator reads it.
- `dp_bytes.log`: `ncu` log with the DRAM bytes and the time of every launch. The estimator reads it.
- `I_beta_summary.txt`: launches, FP64 operations, bytes, time, I and β per time step, for each kernel and in total.

I = FP64 operations / DRAM bytes, and β = DRAM bytes / (peak bandwidth × time). These totals cover **every** kernel of the
step. The estimator leaves out the two kernels outside the timer and divides β by the achievable fraction η
([Step 2](#step-2---decomposition-of-kernel-time)), so its totals differ slightly.

### Measure the time

`bash measure_time.sh RTX6000-Ada` runs the four builds one after the other. Nothing else may run on the GPU.

**Output** (`<build>` is `fp64`, `fp32`, `amp` or `smp`):

- `results/logs/<GPU>/rk_time_<build>.txt`: **the measured time.** The header gives the mean time per step (`mean_s`), the
  standard deviation and the minimum, in seconds. Below it is the time of every step.
- `results/logs/<GPU>/run_<build>.log`: screen output of the run: grid, residuals, and the mean time per step in ms.
- `results/mean_profile_<build>.txt`: mean velocity and Reynolds stresses against y+, for the [DNS check](#check-the-flow-against-the-dns).
- `channel/log_omega_max.txt`: written by the FP64 build only, used to [find the SMP split](#find-the-smp-split).

**What is timed:** the three Runge–Kutta stages and the residual monitoring, once per step, after all GPU kernels have
finished. Saving the old solution, the flow statistics and file output are not included. The first 100 steps are left out of the mean.

### Find the SMP split

The split needs a *developed* flow, and the 5000-step timing run is too short for that. Only `ny` has to match, so use a
coarse grid in x and z:

1. In `input.nml` set `nx = 64, ny = 256, nz = 64, nsteps = 250000`. The run must pass time 160 (printed in the log):
   the initial turbulence first dies down (time 50 to 100) and only then recovers to its final level.
2. Run `./channel_fp64`. It writes `log_omega_max.txt` in `channel/`: the plane maximum of log10(strain rate) for each `j`.
3. Look at the file and set `SPLIT_CUTOFF` in `estimator_cfg.py`. **Then restore `input.nml`.**
4. Run the estimator (next section). It prints `NJ_split`. Put this number in `input.nml` as `nj_split` and time the SMP build
   again: `bash measure_time.sh RTX6000-Ada smp`.

Every complete FP64 run overwrites `log_omega_max.txt`, so do this after the timing runs. `nj_split = 128` in `input.nml` is only
a starting value.

### Estimate and compare the times

Set `gpu` in `channel/estimator_cfg.py`, then from the repository root:

```bash
python3 mpest/run.py channel
grep mean_s results/logs/RTX6000-Ada/rk_time_*.txt
```

The first command prints the estimated times, the second one the measured times.

**Output of the estimator, in `results/estimates/<GPU>/`:**

- `channel_<GPU>_estimate.txt`: **the result.** Time per step and speed-up of FP64 (`DP`), FP32 (`SP`), AMP and SMP, then the
  time of each kernel.
- `channel_kernels.txt`: the profiled FP64 time of each kernel, split into memory, arithmetic and latency, with its I and β.
- `channel_split.txt`: the SMP split: `NJ_split`, the number of FP64 and FP32 planes, and the FP32 fraction `f`.
- `channel_scan.txt`: what was found in the source code, per kernel: memory traffic relative to FP64, and number of
  FP32/FP64 conversions.

**Estimated and measured time per step** on an RTX 6000 Ada (256³ grid, SMP split at plane 128, measured over 4900 steps):

| strategy | estimated (ms) | measured (ms) | difference | estimated speed-up | measured speed-up |
|---|---|---|---|---|---|
| FP64 (`DP`) | 62.8 | 64.2 | −2 % | 1.00× | 1.00× |
| FP32 (`SP`) | 31.9 | 29.8 | +7 % | 1.97× | 2.16× |
| AMP | 51.7 | 45.8 | +13 % | 1.21× | 1.40× |
| SMP | 47.4 | 46.5 | +2 % | 1.32× | 1.38× |

The SMP times are only comparable if the split is the same in both. To get the SMP estimate of this table, add `NJ_SPLIT = 128`
to `channel/estimator_cfg.py`, the same value as `nj_split` in `input.nml`. Without it, the estimator takes the split from
`log_omega_max.txt`.

### Check the flow against the DNS

To check that the solver works, we ran the case once on a small grid and compared it with the DNS of
Bernardini, Pirozzoli and Orlandi (2014), taken from the
[DNS database of the Sapienza University of Rome](https://newton.dma.uniroma1.it/channel/) ([details below](#the-dns-reference-data)).

| setting | value |
|---|---|
| build | FP32 |
| grid | `nx = 96, ny = 64, nz = 96` |
| time steps | `nsteps = 160000`, averages from step `nstat = 70000` on (time 160 to 369) |
| flow | `re = 2800, mach = 0.3, force = 0.00413` |
| time step | `cfl = 1.5` |

![Channel-flow solver compared with the DNS](results/results_comp/dns_check_96x64x96.png)

The solver compares well with the DNS. The friction Reynolds number is 184 (DNS: 183). Between y+ = 5 and 100 the mean velocity
is within 1 % and the Reynolds stresses are within about 7 %. The figure stops at y+ = 100, because above it the two are not comparable: this case has a
symmetry plane at the channel centre, which forces the wall-normal fluctuation to zero, while the DNS is a full channel.

This check only concerns the flow. The profile and the timing use the default 256³ grid and 5000 steps, too short for a
developed flow.

**To repeat it**, put the settings above in `input.nml` (and `nj_split = 32` for the SMP build), run a build, e.g. `./channel_fp32`
(about 25 minutes on a GTX 1650). Delete old `results/mean_profile_*.txt` files from timing runs, then in `channel/` run
`mv mean_profile_*.txt ../results/` and `python3 compare.py`. It prints a table and, with matplotlib installed, draws the same
figure and saves it as `results/compare.png`. The builds will not agree exactly with each other: turbulence is chaotic, so only the averages can be compared, and these
still vary by a few per cent. Restore `input.nml` afterwards.

### The DNS reference data

`channel/reference/chann180.dat` is a direct numerical simulation of incompressible turbulent channel flow at friction Reynolds number 183.

- **Source:** the DNS database of the Sapienza University of Rome, <https://newton.dma.uniroma1.it/channel/>. The file is an
  unchanged copy of <https://newton.dma.uniroma1.it/channel/stat/chann180.dat>, downloaded on 30 December 2026.
- **Columns:** `y`, `y+`, `U+`, `u'+`, `v'+`, `w'+`, `u'v'+`, then three vorticity fluctuations. A prime means r.m.s. The
  profiles are averaged over both halves of the channel; `y` is in half-heights.
- **Why it applies here:** at Mach 0.3 the flow is close to incompressible.
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is not covered by the MIT License of this repository. If you use it, cite:

> M. Bernardini, S. Pirozzoli, P. Orlandi (2014). Velocity statistics in turbulent channel flow up to Re_τ = 4000.
> *Journal of Fluid Mechanics* 742, 171–191. [doi:10.1017/jfm.2013.674](https://doi.org/10.1017/jfm.2013.674)

---

## The framework

![Flowchart of the estimation framework](docs/estimator_flowchart.png)

*The estimation model is inside the dashed box. Vector version: `docs/estimator_flowchart.eps`.*

### Before you start: is FP32 enough?

Run the case of interest in FP32 and check whether it captures both the flow statistics and the instantaneous physics
you need. If it does, use FP32: it offers the largest gain and no mixed-precision strategy is needed.

- With `nvfortran`, the FP64 build is usually the same source compiled with `-r8`. Dropping the flag gives the FP32
  build, provided the source has no hard-coded `real(8)`, `double precision` or `1.0d0`.
- Start FP32 and FP64 from the same developed flow field.
- Do not judge by mean surface quantities alone. Compare second-order statistics (Reynolds stresses) and sensitive
  features such as separation and reattachment as well.
- In FP32, accumulate running statistics with compensated (Kahan) summation. Otherwise the averaging itself loses
  precision and hides the answer.

If FP32 is not enough, estimate AMP and SMP in the six steps below. The scripts group them as follows:

| step | what it does | script | output file in `OUTPUT_DIR` |
|---|---|---|---|
| 1 | inputs | you, then all scripts | |
| 2 | decomposition of kernel time | `mpest/kernel_profile.py` | `<case>_kernels.txt` |
| 3 | traffic ratio | `mpest/source_scan.py` | `<case>_scan.txt` |
| 4 | kernel time in AMP | `mpest/estimate.py` (conversions: `source_scan.py`) | `<case>_<GPU>_estimate.txt` |
| 5 | kernel time in SMP | `mpest/estimate.py` (domain split: `domain_split.py`) | `<case>_split.txt`, `<case>_<GPU>_estimate.txt` |
| 6 | time per iteration and speed-up | `mpest/estimate.py` | `<case>_<GPU>_estimate.txt` |

`mpest/run.py` runs the four scripts. To repeat only some of them, e.g. after changing the AMP arrays, add
`--only source_scan estimate`.

---

## Step 1 - Inputs

### 1a. Accelerator specifications

| symbol | meaning | where it is set |
|---|---|---|
| $`B`$ | peak DRAM bandwidth | `GPUS` in `mpest/common.py` |
| $`P_{64}, P_{32}`$ | peak FP64 and FP32 throughput | computed: 2 × FMA per cycle per SM × $`N_{SM}`$ × $`f_{clk}`$ |
| $`N_{SM}, f_{clk}`$ | number of SMs, boost clock | `GPUS` |
| $`n_{cvt}`$ | FP32↔FP64 conversions per cycle per SM | `CC_RATE`, by compute capability |
| $`n_{thr}`$ | maximum resident threads per SM | `CC_RATE` |

**What to do:** set `PROFILE_GPU` to a name in `GPUS`. V100, A100, H100, H200, B200, RTX 6000 Ada, RTX PRO 6000
Blackwell, L40S and RTX A6000 are included. Variants of one GPU differ in bandwidth (e.g. A100 PCIe and SXM), so
check yours:

```bash
nvidia-smi --query-gpu=name,clocks.max.sm,memory.total --format=csv
```

**GPU not in the table:** add a line `'Name': (DRAM GB/s, SMs, boost GHz, 'compute capability')` to `GPUS`, or set
`PROFILE_GPU = 'custom'` and `CUSTOM_PROFILE_GPU = dict(bw=960, sms=142, clock=2.505, cc='8.9')`. Bandwidth, SM count
and clock are in the GPU's datasheet or architecture whitepaper. The ncu log prints the compute capability (`CC 8.9`) after
each kernel name. If it is missing from `CC_RATE`, take the FP64, FP32 and "type conversions from and to 64-bit types"
rows of the *Arithmetic Instructions* throughput table in the
[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/). For a GPU whose FP64 tensor cores
are faster than its FP64 cores, also add the ratio to `TC64`.

### 1b. Structure of the solver

| symbol | meaning |
|---|---|
| $`\mathcal{A}_r, e_a, w_a^s`$ | distinct arrays in the loop body of kernel $`r`$, their number of elements, and bytes per element under strategy $`s`$ |
| $`\mathcal{A}_r^{cvt}, c_{r,a}`$ | arrays stored in FP32 in AMP but FP64 in the baseline, and the number of their elements read or written per loop iteration |
| $`n_{r,it}`$ | loop iterations per launch (of the innermost loop body) |

There are two ways to provide these.

**Option A: source scan** (`SCAN_MODE = 'fortran'`), for OpenACC Fortran compiled with NVHPC. NVHPC names each kernel
`<routine>_<line>`, and the scanner uses that to find the loop nest.

1. Set `DP_DIR` to the FP64 source folder. **It must be exactly the version you profiled.** If lines have moved,
   the kernel names no longer point to their loops.
2. Create the AMP folder and set `AMP_DIR` to it. You do not need to port, compile or run AMP. Copy the source file(s) that
   *declare* the arrays you want in FP32, and change only those declarations:
   ```fortran
   real,    allocatable, dimension(:,:,:,:) :: q, q_old   ! stays FP64 (compiled with -r8)
   real(4), allocatable, dimension(:,:,:,:) :: rhs        ! FP32 in AMP
   ```
   Names not declared in `AMP_DIR` keep their FP64 declaration.
3. Fill `PARAMS` with **every variable that sizes an array or loop, or switches code on or off**, under its name in the
   source: `PARAMS = dict(nx=256, ny=192, nz=128, use_sponge=0)`. Branches switched off by the case (viscous terms, shock
   capturing, …) are then skipped, since their arrays are never loaded.
4. If sizes are written as expressions such as `ni(blk)`, map them to names:
   `EXPR_SUBS = [(r'\bni\(\w+\)', 'nx'), ...]` (regular expressions on the lower-case source).
5. If the filter or solver calls cuBLAS GEMM, set `AMP_GEMM` to `'sgemm'` or `'dgemm'`, whichever AMP will use. By
   default it is `sgemm` only if a file in `AMP_DIR` calls `cublasSgemm`.

*Which arrays to try in FP32?* Good candidates are recomputed at every sub-step and are not differences of nearly equal
numbers, such as fluxes and stored derivatives. Grid metrics and primitive variables that are differentiated are poor
candidates because of cancellation. The estimator predicts **time only**: test accuracy by demoting one array at a time in
your solver.

**Option B: table** (`SCAN_MODE = 'table'`), for CUDA, HIP, Kokkos, OpenMP or anything the scanner cannot read. Run
`python3 mpest/kernel_profile.py <case folder>` first to get the kernel names, then write one row per kernel in `KERNEL_TABLE`:

```
# columns: kernel jdep rho_SP rho_AMP cvt_AMP trips
compute_primitives_24   1  0.5  0.773  83886080  16777216
```

| column | meaning |
|---|---|
| `jdep` | 1 if the kernel loops over the SMP split direction, else 0 |
| `rho_SP`, `rho_AMP` | traffic ratios $`\rho_{r,32}`$ and $`\rho_{r,AMP}`$ ([Step 3](#step-3---traffic-ratio)) |
| `cvt_AMP` | conversions per launch, $`N_{r,cvt}`$ ([Step 4](#step-4---kernel-time-in-amp)) |
| `trips` | loop iterations per launch, $`n_{r,it}`$. Optional: with 0, SMP latencies are assumed not to overlap |

*Worked example.* `compute_primitives_24` of the channel case reads `q` (5 values per point) and writes `rho`, `u`, `v`, `w`, `p`
and `t` (1 each). AMP stores `q` in FP32.
- FP64 bytes per point: 11 × 8 = 88. AMP: 6 × 8 + 5 × 4 = 68. So `rho_AMP` = 68/88 = 0.773. (The source scan gives 0.776
  because it also counts the ghost cells of the six arrays.)
- Loop iterations: 256³ = 16 777 216.
- 5 values of `q` are read. `q(i,j,k,2)` appears twice, but is loaded and converted once. So `cvt_AMP` = 5 × 16 777 216 = 83 886 080.

### 1c. Roofline profile of the FP64 solver

| symbol | meaning | ncu metric |
|---|---|---|
| $`n_r`$ | launches of kernel $`r`$ per time step | counted from the log |
| $`t_r`$ | execution time per launch | `gpu__time_duration.sum` |
| $`D_r`$ | DRAM traffic per launch | `dram__bytes.sum` |
| $`F_r`$ | FP64 operations per launch | `dadd` + `dmul` + 2 × `dfma`, plus FP64 tensor-core (`dmma`) operations |
| $`\eta`$ | achievable fraction of $`B`$ | computed from $`D_r/t_r`$ |

Profile the FP64 build on the GPU you want the estimate for, with the grid and input of the case of interest.

**`channel/profile_gpu.sh` does (i) to (iii) and (v) in one go.** For your own solver, copy it and change the block at the top: the
program, the input file, and how to set the number of time steps. It does not count tensor-core operations, so add the DMMA
metric of (iii) if your solver calls DGEMM. The commands it runs are explained below.

#### (i) Check that you may read the counters

```bash
ncu --metrics dram__bytes.sum --launch-count 1 ./solver
```

`ERR_NVGPUCTRPERM` means the hardware counters are restricted to administrators, which is common on shared clusters
and cloud instances. On your own machine, run `ncu` with `sudo`, keeping the environment:

```bash
sudo env PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$(which ncu)" ... ./solver
```

or allow all users and reboot:

```bash
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
```

On a cluster, ask the administrators to do this on the GPU nodes.

`ncu` ships with the CUDA toolkit (e.g. `/usr/local/cuda-12.6/bin/ncu`) and with the NVIDIA HPC SDK
(`<nvhpc>/Linux_x86_64/<version>/compilers/bin/ncu`). Use a version recent enough for your GPU.

#### (ii) Find the launches of one time step

`ncu` is slow, so profile only a window of launches: skip the start-up with `--launch-skip` and stop after
`--launch-count`. To find both numbers, run the solver for 5 and for 10 time steps under Nsight Systems, which is much
faster, and count the launches:

```bash
# set the number of time steps to 5 in the solver input, run this, then repeat with 10
N=5
nsys profile -t cuda,openacc --sample=none --cpuctxsw=none -o prof_n$N --force-overwrite true ./solver
nsys stats --report cuda_gpu_kern_sum --format csv -o prof_n$N prof_n$N.nsys-rep
awk -F, 'FNR>1 {gsub(/"/,"",$3); n+=$3} END {print n}' prof_n${N}_cuda_gpu_kern_sum.csv   # total launches
```

With `L5` and `L10` the two totals:

```
launches per time step  PER   = (L10 - L5) / 5
set-up launches         SETUP = L5 - 5*PER
--launch-skip   SKIP  = SETUP + 10*PER      (10 warm-up steps)
--launch-count  COUNT = PER                 (one whole time step)
```

For example, 8 set-up launches and 903 launches per step give `--launch-skip 9038 --launch-count 903`.

- If `PER` is not an integer, some kernels do not run at every step (output, monitoring). Turn them off for the profile.
- Set the solver to run at least 12 time steps for the profile, so that the window is reached.

#### (iii) Collect the two logs

Use **two separate passes** over the same window, so that each kernel runs once, without replay, while its bytes and
time are recorded.

```bash
# Pass 1: DRAM bytes and time -> BYTES_LOG
ncu --clock-control none --cache-control none \
    --metrics dram__bytes.sum,gpu__time_duration.sum \
    --launch-skip $SKIP --launch-count $COUNT ./solver > dp_bytes.log 2>&1

# Pass 2: floating-point operations -> AI_LOG
ncu --metrics sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum,sm__sass_thread_inst_executed_op_dfma_pred_on.sum \
    --launch-skip $SKIP --launch-count $COUNT ./solver > dp_ai.log 2>&1
```

The two options in pass 1 make the profile match a production run:
- `--clock-control none` keeps the boost clock. By default ncu locks the GPU to its base clock.
- `--cache-control none` keeps the L2 contents between kernels. By default ncu flushes them, which overestimates $`D_r`$.

Pass 2 needs neither, since instruction counts do not depend on clocks or caches.

**If the solver calls cuBLAS DGEMM**, the FP64 tensor cores do work that `dadd`, `dmul` and `dfma` do not count. Add the
DMMA metric to pass 2. Its name depends on the GPU, so ask ncu:

```bash
ncu --query-metrics | grep dmma      # append .sum to the name it prints
```

| GPU | metric |
|---|---|
| A100, H100, H200 | `sm__inst_executed_pipe_tensor_op_dmma.sum` |
| B200 | `sm__inst_executed_pipe_tensor_subpipe_dmma.sum` |
| RTX PRO 6000 Blackwell | `sm__inst_executed_pipe_fp64_op_dmma.sum` |
| V100, RTX 6000 Ada | none needed: DGEMM runs on the FP64 cores and is counted by `dfma` |

If no such metric is listed, use `sass__inst_executed_per_opcode` with `--print-metric-instances details`; the estimator
reads its `DMMA:` count.

#### (iv) On a cluster

Both passes fit in one batch job. This is a SLURM example; adapt the partition, modules and paths:

```bash
#!/bin/bash
#SBATCH --job-name=mpest_profile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --partition=gpu            # your GPU partition
#SBATCH --output=profile_%j.out

module load nvhpc                  # or: export PATH=/path/to/cuda/bin:$PATH
cd "$SLURM_SUBMIT_DIR"

EXE=./solver                       # FP64 build
SKIP=9038                          # from (ii)
COUNT=903
FP64=sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum,sm__sass_thread_inst_executed_op_dfma_pred_on.sum
DMMA=$(ncu --query-metrics 2>/dev/null | awk '$1 ~ /^sm__inst_executed_pipe_.*dmma$/ {print $1".sum"}' | paste -sd, -)

nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv
ncu --version

ncu --clock-control none --cache-control none --metrics dram__bytes.sum,gpu__time_duration.sum \
    --launch-skip $SKIP --launch-count $COUNT $EXE > dp_bytes.log 2>&1
ncu --metrics $FP64${DMMA:+,$DMMA} \
    --launch-skip $SKIP --launch-count $COUNT $EXE > dp_ai.log 2>&1

grep -l ERR_NVGPUCTRPERM dp_*.log && echo "no permission to read the GPU counters: ask the administrators"
```

- Request the GPU exclusively and run the passes one after the other. Another job on the same GPU corrupts $`D_r`$ and $`t_r`$.
- If the solver reads its input from standard input, add `< input.in` after `$EXE`.
- The step in (ii) can go in a similar job.

#### (v) Check the logs

```bash
grep -c 'dram__bytes.sum ' dp_bytes.log            # must equal COUNT
grep -c 'op_dadd_pred_on.sum ' dp_ai.log           # must equal COUNT
```

A lower count usually means the solver stopped before the window ended: increase its number of time steps.

#### (vi) Tell the estimator what one time step is

- **Count mode** (simplest). With the window of (ii), set `LOG_ITERATIONS = 1`. For a window of `N*PER` launches, set `N`.
  *Every* kernel launched in the step is counted, including statistics or inflow generation.
- **Marker mode**, to leave routines out of the timed step. Set `ITER_OUTSIDE` to the routines to exclude (comma-separated),
  and `ITER_STAGE_KERNEL` to a routine launched exactly once per sub-step (`RK_STAGES` times per time step). Give routine names
  without the line number. The excluded routines must be launched as **one contiguous block** per time step; if they are
  spread over the step, use count mode. Profile at least `2*PER` launches.

`DP_MEASURED_S` is optional: the measured time per step of a normal FP64 run. All $`t_r`$ are then rescaled to sum to it. Your timer must
cover the same kernels as the chosen time step.

---

## Step 2 - Decomposition of kernel time

The measured time $`t_r`$ is bounded below by a memory and a compute component. What remains is a latency component, the
time the kernel spends waiting:

```math
t_{r,mem} = \frac{D_r}{\eta B}, \qquad
t_{r,fp} = \frac{F_r}{P_{64}}, \qquad
t_{r,lat} = t_r - \max(t_{r,mem},\, t_{r,fp}) \ge 0,
\qquad \eta = \frac{1}{B}\max_r\left(\frac{D_r}{t_r}\right)
```

The same loads and stores are issued whatever their precision, so $`t_{r,lat}`$ is assumed not to change with precision.
$`t_{r,mem}`$ and $`t_{r,fp}`$ are rescaled in Steps 4 and 5.

**What to check** in `<case>_kernels.txt`:
- `launches_per_iter` equals `PER` (less the excluded kernels in marker mode).
- `T_DP_s` is close to the measured time per step of an unprofiled run.
- `eta` is typically about 0.7 to 1. A value of exactly 1 can mean that the bandwidth of `PROFILE_GPU` is too low.
- `beta_iter` is the fraction of the time spent moving data at the achievable bandwidth. The higher it is, the more
  a reduction in bytes shortens the runtime. When it is low, expect little gain from AMP.

## Step 3 - Traffic ratio

The change in DRAM traffic follows from the arrays each kernel touches:

```math
\rho_{r,s} = \frac{\sum_{a\in\mathcal{A}_r} e_a\, w_a^{s}}{\sum_{a\in\mathcal{A}_r} e_a\, w_a^{64}}
```

For FP32, $`w_a = 4`$ for all floating-point arrays while integer arrays keep their size, so $`\rho_{r,32} \approx 0.5`$.
For AMP, $`w_a = 4`$ only for the arrays declared in FP32, so $`0.5 \le \rho_{r,AMP} \le 1`$. Each array counts once per
kernel: repeated stencil accesses to neighbouring points are assumed to be served from the cache.

**What to check** in `<case>_scan.txt`:
- `unmapped` lists kernels that were not found in the source. They get `rho_SP = 0.5` and `rho_AMP = 1`. Library kernels
  (`cublas_*`) are expected here. For any other kernel, check that the source is the profiled version, or use table mode.
- `trips` matches the loop size you expect. If not, a name is missing from `PARAMS`.
- `converted_arrays` lists the arrays you demoted. If it is `-` everywhere, the scanner did not see your `real(4)` declarations.

## Step 4 - Kernel time in AMP

In AMP the arithmetic is still FP64, so every element read from or written to an FP32 array needs a conversion:

```math
N_{r,cvt} = n_{r,it}\sum_{a\in\mathcal{A}_r^{cvt}} c_{r,a}, \qquad
t_{r,cvt} = \frac{N_{r,cvt}}{C}, \qquad C = n_{cvt}\,N_{SM}\,f_{clk}
```

```math
t_{r,AMP} = \max(\rho_{r,AMP}\, t_{r,mem},\; t_{r,fp}) + t_{r,lat} + t_{r,cvt}
```

An element read several times in the same loop body counts once, because the compiler loads and converts it once. A statement
outside an inner loop counts only with the iterations of the loops around it.

Conversions add to the latency because each lies on the dependency chain between a load, the FP64 operation and the store.

**In practice:** conversions are cheap on server GPUs ($`n_{cvt}`$ = 16) but eight times slower per SM on workstation GPUs
($`n_{cvt}`$ = 2). If AMP gains little there, look for kernels with a large `cvt_AMP` and a `rho_AMP` close to 1: keep those arrays in FP64.
To try another set of arrays, edit the declarations in `AMP_DIR` and run `python3 mpest/run.py <case folder> --only source_scan estimate`.
No new profile is needed.

## Step 5 - Kernel time in SMP

The domain is split into an FP64 block and an FP32 block. Points where $`\log(\omega)`$ exceeds a threshold
$`\omega_{th}`$ go to the FP64 block, where $`\omega = \sqrt{2 S_{ij} S_{ij}}`$ is the strain rate magnitude. The work of each block is

```math
\sigma_p = \begin{cases} N_p/N, & \text{kernels scaling with the number of points} \\ 1, & \text{otherwise} \end{cases}
\qquad p \in \{64, 32\}
```

where $`N_p`$ includes the ghost cells of the block, so $`\sigma_{64}+\sigma_{32}`$ is slightly above 1.

**How to make the split.** The estimator splits along **one** grid direction, `SPLIT_DIM`, typically wall-normal. Planes
`1 … NJ_split` are FP64 and the rest FP32, so the region that needs FP64 must be at the low-index end. No SMP source is needed.

1. Compute $`\omega`$ from a developed FP64 flow field of the case, not from a uniform initial condition.
2. Write the maximum of $`\log_{10}\omega`$ over each plane to a text file, for example:
   ```fortran
   do j = 1, nj
     write(10,*) j, log10(max(maxval(omega(:,j,:)), 1.0e-30))
   end do
   ```
3. Set `SPLIT_FILE` to this file and `SPLIT_CUTOFF` to $`\omega_{th}`$, in the same logarithm. The split is the first
   plane whose maximum is below the cutoff.
4. Set `NJ_GHOST` to the ghost layers each block needs at the interface for your widest stencil or filter.

The threshold is empirical. Plot the plane maxima, or contours of $`\log\omega`$, and choose a value that keeps all the
unsteady regions in FP64. Alternatives: `NJ_SPLIT = <plane>` without a file fixes the split directly, and `SPLIT_FORMAT = 'fortran'`
reads a 3D unformatted field (record layout in `mpest/domain_split.py`).

**Kernel time.** The two blocks run asynchronously on separate CUDA streams. Their traffic and arithmetic share the same
hardware and add up. Their latencies overlap only if both kernels fit on the GPU at once, i.e. within the resident thread
capacity $`\Theta = n_{thr} N_{SM}`$:

```math
t_{r,lat}^{SMP} = \begin{cases}
\max(\sigma_{64},\sigma_{32})\, t_{r,lat}, & n_{r,it}(\sigma_{64}+\sigma_{32}) \le \Theta \\
(\sigma_{64}+\sigma_{32})\, t_{r,lat}, & n_{r,it}(\sigma_{64}+\sigma_{32}) > \Theta
\end{cases}
```

```math
t_{r,SMP} = \max\left[(\sigma_{64}+\sigma_{32}\,\rho_{r,32})\, t_{r,mem},\;
\left(\sigma_{64}+\sigma_{32}\frac{P_{64}}{P_{32}}\right) t_{r,fp}\right] + t_{r,lat}^{SMP}
```

**In practice:** the gain grows with the FP32 fraction `f` in `<case>_split.txt`. Kernels over grid points usually
exceed $`\Theta`$ by far (a few hundred thousand threads), so overlap (`smp_overlap = 1` in the output) is limited to small kernels.

## Step 6 - Time per iteration and speed-up

```math
T_{64} = \sum_r n_r t_r, \qquad T_s = \sum_r n_r t_{r,s}, \qquad S_s = \frac{T_{64}}{T_s}, \qquad s \in \{AMP, SMP\}
```

`<case>_<GPU>_estimate.txt` gives, per strategy, the time per iteration `T_s` (s), the `speedup`, and `wall_h`, the hours for
`NSTEPS` iterations. The `#K` lines below give the time per launch of every kernel, sorted by its share of the FP64 time. Start
there to see which kernels gain and which limit the speed-up.

Compare the strategies, then implement the most promising one and measure it. When you measure, time only the loop
that was profiled, wait for all GPU kernels to finish before reading the clock, and average over many iterations.

### What the code adds to these equations

- **Tensor cores.** DGEMM operations counted as DMMA run at the FP64 tensor-core rate, not at $`P_{64}`$.
- **cuBLAS GEMMs** are compute-bound. Their residual scales with the arithmetic time instead of staying constant, and in AMP they run at $`P_{32}`$ if `AMP_GEMM = 'sgemm'`.
- **$`\eta`$** is taken over kernels longer than 0.5 ms, since the bandwidth measured on very short kernels is unreliable (0.9 if there are none).
- **SMP synchronisation.** Two launch latencies and the ghost-cell copy are added per sub-step. They are normally negligible.
- **Launch latency.** $`T_s`$ cannot fall below the number of launches × `T_LAUNCH`.
- **Another GPU.** Set `TARGET_GPU` to estimate for a GPU other than the profiled one. Bandwidth and throughput are rescaled, and
  latency is scaled with $`N_{SM} f_{clk}`$. This is much less certain, so profile on the target GPU whenever you can.

---

## Config reference

`estimator_cfg.py` is a Python file of `UPPER_CASE = value` lines. Relative paths start from its folder. All keys and
defaults are in `DEFAULTS` in `mpest/common.py`. A minimal config for an OpenACC Fortran solver:

```python
CASE_NAME = 'my_case'
PROFILE_GPU = 'A100-80GB-PCIe'                 # Step 1a
PARAMS = dict(nx=768, ny=256, nz=128)          # Step 1b: sizes and flags, named as in the source
GRID_DIMS = ('nx', 'ny', 'nz')
SPLIT_DIM = 'ny'
RK_STAGES = 4

BYTES_LOG = 'dp_bytes.log'                     # Step 1c
AI_LOG = 'dp_ai.log'
LOG_ITERATIONS = 1

SPLIT_FILE = 'log_omega_max.txt'               # Step 5
SPLIT_CUTOFF = 0.5
NJ_GHOST = 3

SCAN_MODE = 'fortran'                          # Step 1b
DP_DIR = 'src_fp64'
AMP_DIR = 'src_amp'
NSTEPS = 1000000                               # Step 6, optional
```

| key | default | meaning |
|---|---|---|
| `TARGET_GPU` | `PROFILE_GPU` | GPU to estimate for |
| `CUSTOM_PROFILE_GPU`, `CUSTOM_TARGET_GPU` | | `dict(bw, sms, clock, cc)`, used with the GPU name `'custom'` |
| `OUTPUT_DIR` | `results` | where the output files go |
| `NBLOCKS` | 1 | grid blocks, each of size `GRID_DIMS` |
| `ITER_OUTSIDE`, `ITER_STAGE_KERNEL` | | marker mode, instead of `LOG_ITERATIONS` |
| `DP_MEASURED_S` | | measured FP64 time per step, s |
| `NJ_SPLIT` | | fixed split plane, instead of `SPLIT_CUTOFF` |
| `DP_REAL`, `SP_REAL`, `AMP_REAL` | 8, 4, 8 | bytes of a default `real` in each build |
| `SP_DIR` | `DP_DIR` | FP32 source, if it is a separate one |
| `SOURCE_EXT`, `SKIP_FILES` | `.F90`, `.f90` | file extensions to scan; parts of file names to ignore (old copies) |
| `EXPR_SUBS`, `AMP_GEMM` | | see Step 1b |
| `KERNEL_TABLE` | | table mode, see Step 1b |
| `HALO_VARS`, `HALO_BYTES` | 5, 12 | values exchanged per ghost point in SMP, and bytes per value |
| `T_LAUNCH` | `5e-6` | kernel launch latency, s |

## Limits

- The profile needs access to the GPU's hardware performance counters.
- The estimate covers time only. It says nothing about the accuracy of AMP or SMP.
- Changes in cache hit rate, register use or occupancy between precisions are not modelled, nor are host–device
  transfers or MPI communication.
- SMP is split along one direction only.
- The source scanner recognises common Fortran 90 + OpenACC patterns and is not a compiler. It may miss generated loops,
  pointer remapping or arrays passed with another shape. Check the items listed under Step 3.

## Files

```
mpest/common.py            GPU table, config defaults and loader
mpest/kernel_profile.py    reads the ncu logs, splits the kernel times   (Step 2)
mpest/domain_split.py      SMP domain split                              (Step 5)
mpest/source_scan.py       traffic ratios, conversions, work fractions   (Steps 3-5)
mpest/estimate.py          AMP and SMP times, speed-up                   (Steps 4-6)
mpest/run.py               runs the four scripts
channel/SP_DP, AMP, SMP    source of the channel-flow solver
channel/Makefile           compiles it
channel/input.nml          grid, number of steps, flow, SMP split
channel/estimator_cfg.py   estimator config of this case
channel/profile_gpu.sh     launches per step, I and beta on your GPU
channel/measure_time.sh    measured time per step of the four builds
channel/compare.py         compares the flow with the DNS
channel/reference/         DNS data
results/logs/<GPU>/        profile logs and measured times
results/estimates/<GPU>/   output of the estimator
results/results_comp/      figure of the DNS check
results/                   also: mean_profile_<build>.txt, compare.png
docs/                      flowchart
```

## How to cite

If you use this tool, can cite the following paper ([arXiv:2612.45048](https://arxiv.org/abs/2612.45048)):

```bibtex
@misc{ruikar2026precisionmattersarithmeticspatial,
      title={Precision Where It Matters: Arithmetic and Spatial Mixed Precision for Faster, Energy-Efficient Turbulence Simulations on GPUs},
      author={Kartik Ruikar and CP AbdulGafoor and Ritu Raj Kumar and BB Raghuram and Nagabhushana Rao Vadlamani},
      year={2026},
      eprint={2612.45048},
      archivePrefix={arXiv},
      primaryClass={physics.flu-dyn},
      url={https://arxiv.org/abs/2612.45048},
}
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Kartik Ruikar and Nagabhushana Rao Vadlamani.
You may use, modify and redistribute the code, including commercially,
as long as the copyright and licence notice are kept.
