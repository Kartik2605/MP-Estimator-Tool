# MP-Estimator

Estimates the **time per iteration and speed-up of mixed precision** for a GPU-based solver before its implementation. It needs one Nsight Compute profile of the solver in FP64 and a static analysis of its source code.

The tool accompanies the paper [*Precision Where It Matters: Arithmetic and Spatial Mixed Precision for Faster, Energy-Efficient Turbulence Simulations on GPUs*](https://arxiv.org/abs/2612.45048). The paper (a) introduces two mixed-precision strategies, AMP and SMP, guided by where the FP32 error originates in the solver and in the flow, (b) performs a kernel-level roofline analysis on six GPU architectures from the V100 to the B200, and (c) develops the framework implemented here to estimate the gains before implementation. The strategies are assessed on the transitional flow around a NACA 0012 airfoil and on a supersonic turbulent boundary layer at Mach 1.3. For the boundary layer case studied, the estimated time per iteration is within 10 % of the measured time on all five GPUs tested.

| strategy | name in the output | meaning |
|---|---|---|
| **FP64** | `DP` | everything in FP64: the profiled baseline |
| **FP32** | `SP` | everything in FP32 |
| **AMP** | `AMP` | arithmetic mixed precision: selected arrays are stored in FP32, the arithmetic stays in FP64 |
| **SMP** | `SMP` | spatial mixed precision: one block of the domain runs in FP64 and the rest in FP32, concurrently on the same GPU |

The estimate is a screening tool. It tells you whether significant savings are possible for your combination of
solver, problem and GPU. Any savings it predicts must still be confirmed by measurement.

Requirements: Python ≥ 3.8 (standard library) for the estimator; an NVIDIA GPU with Nsight Compute (`ncu`).

## Contents

- [About the framework](#about-the-framework): the six steps, and where each is done in the code
- [Using the estimator](#using-the-estimator): profile, config, limits and files
- [Worked example: turbulent channel flow](#worked-example-turbulent-channel-flow): a small solver to try the estimator on, and the expected results
- [How to cite](#how-to-cite)

## About the framework

The framework predicts the speed-up of AMP and SMP before either is implemented. It follows Section 4.2 of the [paper](#how-to-cite).

![Flowchart of the estimation framework](docs/estimator_flowchart.png)

The case of interest is first run in FP32. If FP32 captures both the flow statistics and the instantaneous physics of interest,
it offers the largest gain and no mixed-precision strategy is needed. Otherwise, the gains of AMP and SMP are estimated in six steps.
Steps 2 to 5 are evaluated for every kernel $`r`$.

**Step 1 - Inputs.** Three inputs are gathered: (a) the specifications of the GPU, (b) the structure of the solver, i.e., the arrays
and loops of each kernel, and (c) a roofline profile of the FP64 solver. The profile gives the launches per time step $`n_r`$, and the time $`t_r`$,
DRAM traffic $`D_r`$ and FP64 operations $`F_r`$ per launch.
- *In the code:* (a) is the `GPUS` table in `mpest/common.py`, (b) is read from the source by `mpest/source_scan.py`, and (c) is collected by `channel/profile_gpu.sh`.

**Step 2 - Decomposition of kernel time.** The measured time is split into a memory, a compute and a latency component. Here, $`B`$ is the
peak bandwidth, $`\eta`$ its achievable fraction, and $`P_{64}`$ the peak FP64 throughput.

```math
t_{r,mem} = \frac{D_r}{\eta B}, \qquad t_{r,fp} = \frac{F_r}{P_{64}}, \qquad t_{r,lat} = t_r - \max(t_{r,mem},\, t_{r,fp})
```

- *In the code:* `mpest/kernel_profile.py` reads the two profiler logs and writes `<case>_kernels.txt`.

**Step 3 - Traffic ratio.** The change in DRAM traffic follows from the arrays $`a`$ of each kernel, their number of elements $`e_a`$, and their
bytes per element $`w_a`$ under strategy $`s`$.

```math
\rho_{r,s} = \frac{\sum_a e_a\, w_a^{s}}{\sum_a e_a\, w_a^{64}}
```

- *In the code:* `mpest/source_scan.py` finds the loops of each kernel in the source and writes `<case>_scan.txt`.

**Step 4 - Kernel time in AMP.** The arithmetic remains in FP64. Each element read from or written to an FP32 array is hence converted. The
$`N_{r,cvt}`$ conversions are performed at the conversion throughput $`C`$ of the GPU.

```math
t_{r,AMP} = \max(\rho_{r,AMP}\, t_{r,mem},\; t_{r,fp}) + t_{r,lat} + \frac{N_{r,cvt}}{C}
```

- *In the code:* `mpest/source_scan.py` counts the conversions, and `mpest/estimate.py` evaluates the time.

**Step 5 - Kernel time in SMP.** The domain is split into an FP64 and an FP32 block by a threshold on the strain rate magnitude. The blocks carry the
fractions $`\sigma_{64}`$ and $`\sigma_{32}`$ of the work, including their ghost cells. Their traffic and arithmetic add up. Their latencies overlap only if both
kernels fit on the GPU at the same time.

```math
t_{r,SMP} = \max\left[(\sigma_{64}+\sigma_{32}\,\rho_{r,32})\, t_{r,mem},\; \left(\sigma_{64}+\sigma_{32}\frac{P_{64}}{P_{32}}\right) t_{r,fp}\right] + t_{r,lat}^{SMP}
```

- *In the code:* `mpest/domain_split.py` sets the split and writes `<case>_split.txt`, and `mpest/estimate.py` evaluates the time.

**Step 6 - Time per iteration and speed-up.** The kernel times are summed over all kernels, weighted by their launches per time step.

```math
T_s = \sum_r n_r\, t_{r,s}, \qquad S_s = \frac{T_{64}}{T_s}, \qquad s \in \{AMP, SMP\}
```

- *In the code:* `mpest/estimate.py` writes the result to `<case>_<GPU>_estimate.txt`.

---

## Using the estimator

The estimator needs two things for a new solver: a profile of the FP64 build and a config file. `mpest/run.py` then runs Steps 2 to 6 in one go:

```bash
python3 mpest/run.py <case folder>
```

**Profile:** Copy `channel/profile_gpu.sh` and change the block at its top, i.e., the program, the input file, and how the number of time steps is set.
The script finds the launches of one time step and writes two logs: one with the bytes and times, the other with the FP64 operations. It requires
access to the hardware counters of the GPU, which is often restricted to administrators on shared clusters. The
script does not count the operations of cuBLAS DGEMM on the A100, H100, H200, B200 and RTX PRO 6000. The DMMA metric of `ncu` has to be added for solvers that call it.

**Configuration:** Each case is a folder with an `estimator_cfg.py`. Its relative paths start from that folder.

```python
CASE_NAME = 'my_case'
PROFILE_GPU = 'A100-80GB-PCIe'           # a name from GPUS in mpest/common.py
PARAMS = dict(nx=768, ny=256, nz=128)    # grid sizes and switches, named as in the source
GRID_DIMS = ('nx', 'ny', 'nz')
RK_STAGES = 4
BYTES_LOG = 'dp_bytes.log'               # the two logs of the profile
AI_LOG = 'dp_ai.log'
LOG_ITERATIONS = 3                       # time steps in the logs (3 in profile_gpu.sh)
DP_DIR = 'src_fp64'                      # FP64 source, exactly the version profiled
AMP_DIR = 'src_amp'                      # files in which the chosen arrays are declared real(4)
SPLIT_DIM = 'ny'                         # direction of the SMP split
NJ_SPLIT = 128                           # planes 1 to 128 in FP64
NJ_GHOST = 3                             # ghost layers at the interface
```

Neither strategy has to be implemented. AMP needs only the changed declarations, and SMP only the split plane. The split can also be obtained from a
developed FP64 flow field. `SPLIT_FILE` then lists the plane maxima of $`\log_{10}\omega`$, where $`\omega`$ is the strain rate magnitude, and `SPLIT_CUTOFF`
sets the threshold. Two more settings are often useful. `ITER_OUTSIDE` and `ITER_STAGE_KERNEL` replace `LOG_ITERATIONS` to leave routines out of
the timed step, as in `channel/estimator_cfg.py`. A GPU missing from the table is added as one line in `GPUS`. All other keys are described in `mpest/common.py`.

**Limitation:** The source scan reads OpenACC Fortran compiled with NVHPC and is not a compiler. Kernels it cannot find are listed as `unmapped` in
`<case>_scan.txt`. For other languages, set `SCAN_MODE = 'table'` and give one row per kernel in `KERNEL_TABLE`, with the columns
`kernel jdep rho_SP rho_AMP cvt_AMP trips` (explained in `mpest/source_scan.py`). The split is one-dimensional, with the FP64 block at the low-index end. Changes in cache
hit rate, host-device transfers and MPI communication are not modelled. The estimate covers time only, and the accuracy of AMP and SMP has to be tested separately.

**Files:** The repository is organised as follows.

| path | content |
|---|---|
| `mpest/` | the estimator: one script per task as listed in the six steps, `run.py` to run them all, `common.py` for the GPU table and config defaults |
| `channel/` | the worked example: solver source, `Makefile`, `input.nml`, `estimator_cfg.py`, and the scripts to profile, time and compare |
| `results/logs/<GPU>/` | profiler logs and measured times |
| `results/estimates/<GPU>/` | output of the estimator for the worked example |
| `results/results_comp/` | comparison of the flow with the DNS |
| `docs/` | flowchart |

---

## Worked example: turbulent channel flow

The directory `channel/` contains a toy example to try the estimator on: a small GPU solver (OpenACC Fortran) for turbulent flow over a wall. You need an NVIDIA GPU, the NVIDIA HPC SDK (`nvfortran`, `ncu`, `nsys`) and permission to read the GPU counters (the script asks for `sudo` if needed).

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

To run it, compile the four builds, profile the FP64 build on the target GPU, estimate the time per step, and then measure it. Nothing else should run on the GPU during the profile and the measurement.

```bash
cd channel
make GPU=cc89                      # V100: cc70, A100: cc80, H100/H200: cc90
bash profile_gpu.sh RTX6000-Ada    # Calculate launches per step, I and beta (replace RTX6000-Ada with target GPU)
python3 ../mpest/run.py .          # estimated time per step for FP64, FP32, AMP and SMP (set `gpu` in estimator_cfg.py to the same GPU)
bash measure_time.sh RTX6000-Ada   # measured time per step for FP64, FP32, AMP and SMP
```

The estimate is written to `results/estimates/<GPU>/channel_<GPU>_estimate.txt` and the measured times to `results/logs/<GPU>/rk_time_<build>.txt`.

**Estimated and measured time per step** on an RTX 6000 Ada (256³ grid, SMP split at plane 128, measured over 4900 steps):

| strategy | estimated (ms) | measured (ms) | difference | estimated speed-up | measured speed-up |
|---|---|---|---|---|---|
| FP64 (`DP`) | 62.8 | 64.2 | −2 % | 1.00× | 1.00× |
| FP32 (`SP`) | 31.9 | 29.8 | +7 % | 1.97× | 2.16× |
| AMP | 51.7 | 45.8 | +13 % | 1.21× | 1.40× |
| SMP | 47.4 | 46.5 | +2 % | 1.32× | 1.38× |

The SMP times are only comparable if the split is the same in both: `NJ_SPLIT = 128` in `channel/estimator_cfg.py` and
`nj_split = 128` in `channel/input.nml`.

<!-- Turbulent flow over a wall, 3D and compressible, in OpenACC Fortran. No mesh file is needed.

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
`log_omega_max.txt`. -->

<!-- ### Check the flow against the DNS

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
> *Journal of Fluid Mechanics* 742, 171–191. [doi:10.1017/jfm.2013.674](https://doi.org/10.1017/jfm.2013.674) -->

---

## How to cite

The AMP and SMP strategies, the roofline analysis and the estimation framework are introduced in the paper below ([arXiv:2612.45048](https://arxiv.org/abs/2612.45048)). If you use this tool or either strategy in your work, please cite it using the following BibTeX entry:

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
