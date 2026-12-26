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

## Quick start

```bash
python3 mpest/run.py example                          # source-scan mode (OpenACC Fortran)
python3 mpest/run.py example/estimator_cfg_table.py   # table mode (any language)
python3 tests/test_example.py                         # compares both with example/expected*/
```

`example/` is RK3D, a small synthetic 3-stage Runge–Kutta case with its source and ncu logs, so no GPU is needed.
It prints:

```
         s/iter  speed-up      wall h
DP       0.0046     1.00x        0.03
SP       0.0024     1.95x        0.01
AMP      0.0041     1.13x        0.02
SMP      0.0040     1.16x        0.02
```

**For your own solver:**

1. Run the case in FP32. If FP32 is accurate enough, stop here ([below](#before-you-start-is-fp32-enough)).
2. Profile the FP64 build with `ncu` ([Step 1c](#1c-roofline-profile-of-the-fp64-solver)).
3. Copy `example/estimator_cfg.py` into a new case folder and edit it ([config reference](#config-reference)).
4. Run `python3 mpest/run.py <case folder>`.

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
| 2 | decomposition of kernel time | `mpest/step1_profile.py` | `<case>_step1_kernels.txt` |
| 3 | traffic ratio | `mpest/step3_scan.py` | `<case>_step3_scan.txt` |
| 4 | kernel time in AMP | `mpest/step4_estimate.py` (conversions: `step3_scan.py`) | `<case>_<GPU>_estimate.txt` |
| 5 | kernel time in SMP | `mpest/step4_estimate.py` (domain split: `step2_split.py`) | `<case>_step2_split.txt`, `<case>_<GPU>_estimate.txt` |
| 6 | time per iteration and speed-up | `mpest/step4_estimate.py` | `<case>_<GPU>_estimate.txt` |

`mpest/run.py` runs the four scripts in order. `--steps` takes **script** numbers, e.g. `--steps 34` after changing the AMP arrays.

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
| $`\mathcal{A}_r^{cvt}, c_{r,a}`$ | arrays stored in FP32 in AMP but FP64 in the baseline, and their number of references in the loop body |
| $`n_{r,it}`$ | loop iterations per launch |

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
`python3 mpest/step1_profile.py <case folder>` first to get the kernel names, then write one row per kernel in `KERNEL_TABLE`:

```
# columns: kernel jdep rho_SP rho_AMP cvt_AMP trips
compute_rhs_61   1  0.5  0.75  121615200  30403800
```

| column | meaning |
|---|---|
| `jdep` | 1 if the kernel loops over the SMP split direction, else 0 |
| `rho_SP`, `rho_AMP` | traffic ratios $`\rho_{r,32}`$ and $`\rho_{r,AMP}`$ ([Step 3](#step-3---traffic-ratio)) |
| `cvt_AMP` | conversions per launch, $`N_{r,cvt}`$ ([Step 4](#step-4---kernel-time-in-amp)) |
| `trips` | loop iterations per launch, $`n_{r,it}`$. Optional: with 0, SMP latencies are assumed not to overlap |

*Worked example.* `compute_rhs_61` in the RK3D source uses `q` (5 values per point), `pres` (1), `visc` (1) and `rhs` (5).
AMP stores `visc` and `rhs` in FP32.
- FP64 bytes per point: 12 × 8 = 96. AMP: 6 × 8 + 6 × 4 = 72. So `rho_AMP` = 72/96 = 0.75.
- Loop iterations: 254 × 190 × 126 points × 5 components = 30 403 800.
- References to FP32 arrays in the loop body: `visc` once, `rhs` three times. So `cvt_AMP` = 4 × 30 403 800 = 121 615 200.

### 1c. Roofline profile of the FP64 solver

| symbol | meaning | ncu metric |
|---|---|---|
| $`n_r`$ | launches of kernel $`r`$ per time step | counted from the log |
| $`t_r`$ | execution time per launch | `gpu__time_duration.sum` |
| $`D_r`$ | DRAM traffic per launch | `dram__bytes.sum` |
| $`F_r`$ | FP64 operations per launch | `dadd` + `dmul` + 2 × `dfma`, plus FP64 tensor-core (`dmma`) operations |
| $`\eta`$ | achievable fraction of $`B`$ | computed from $`D_r/t_r`$ |

Profile the FP64 build on the GPU you want the estimate for, with the grid and input of the case of interest.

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

**What to check** in `<case>_step1_kernels.txt`:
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

**What to check** in `<case>_step3_scan.txt`:
- `unmapped` lists kernels that were not found in the source. They get `rho_SP = 0.5` and `rho_AMP = 1`. Library kernels
  (`cublas_*`) are expected here. For any other kernel, check that the source is the profiled version, or use table mode.
- `trips` matches the loop size you expect. If not, a name is missing from `PARAMS`.
- `converted_arrays` lists the arrays you demoted. If it is `-` everywhere, the scanner did not see your `real(4)` declarations.

## Step 4 - Kernel time in AMP

In AMP the arithmetic is still FP64, so every reference to an FP32 array needs a conversion:

```math
N_{r,cvt} = n_{r,it}\sum_{a\in\mathcal{A}_r^{cvt}} c_{r,a}, \qquad
t_{r,cvt} = \frac{N_{r,cvt}}{C}, \qquad C = n_{cvt}\,N_{SM}\,f_{clk}
```

```math
t_{r,AMP} = \max(\rho_{r,AMP}\, t_{r,mem},\; t_{r,fp}) + t_{r,lat} + t_{r,cvt}
```

Conversions add to the latency because each lies on the dependency chain between a load, the FP64 operation and the store.

**In practice:** conversions are cheap on server GPUs ($`n_{cvt}`$ = 16) but eight times slower per SM on workstation GPUs
($`n_{cvt}`$ = 2). If AMP gains little there, look for kernels with a large `cvt_AMP` and a `rho_AMP` close to 1: keep those arrays in FP64.
To try another set of arrays, edit the declarations in `AMP_DIR` and run `python3 mpest/run.py <case folder> --steps 34`.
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
reads a 3D unformatted field (record layout in `mpest/step2_split.py`).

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

**In practice:** the gain grows with the FP32 fraction `f` in `<case>_step2_split.txt`. Kernels over grid points usually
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
mpest/common.py          GPU table, config defaults and loader
mpest/step1_profile.py   reads the ncu logs, splits the kernel times   (Step 2)
mpest/step2_split.py     SMP domain split                              (Step 5)
mpest/step3_scan.py      traffic ratios, conversions, work fractions   (Steps 3-5)
mpest/step4_estimate.py  AMP and SMP times, speed-up                   (Steps 4-6)
mpest/run.py             runs the four scripts
tests/test_example.py    checks the example against example/expected*/
example/                 synthetic RK3D case
docs/                    flowchart
```

## How to cite

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Kartik Ruikar and Nagabhushana Rao Vadlamani.
You may use, modify and redistribute the code, including commercially,
as long as the copyright and licence notice are kept.
