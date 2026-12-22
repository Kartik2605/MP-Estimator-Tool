# MP-Estimator

Predicts the **time per iteration, speed-up and GPU memory** of four precision strategies for a GPU solver,
from **one Nsight Compute profile of the all-FP64 build**, without building or running the other variants:

| strategy | meaning |
|---|---|
| **DP**  | everything in FP64 (the profiled baseline) |
| **SP**  | everything in FP32 |
| **AMP** | FP64 arithmetic, selected arrays stored in FP32 (converted on load/store) |
| **SMP** | spatial mixed precision: FP64 in the planes `j = 1 … NJ_split` (e.g. near a wall), FP32 in the rest; the two sub-domains run concurrently and exchange a halo |

It also predicts the same strategies on a **different GPU** than the one profiled (less accurate; see *Accuracy*).

Pure Python ≥ 3.8, standard library only. MIT license.

---

## 1. Quick start (example case RK3D)

```bash
python3 mpest_run.py example                          # source-scan mode (OpenACC Fortran)
python3 mpest_run.py example/estimator_cfg_table.py   # table mode (any code)
python3 test_example.py                               # checks both against example/expected*/
```

`example/` holds **RK3D**, a synthetic test case: a 3-stage explicit Runge–Kutta update of a
5-component field `q` on a 256×192×128 grid. It contains a small made-up OpenACC Fortran source in DP, AMP and SMP variants
(`rk3d_source/`), synthetic ncu logs (`rk3d_dp_bytes.log`, `rk3d_dp_ai.log`) and a split indicator
(`rk3d_indicator.txt`). The outputs go to `example/results/`, and the last one is printed:

```
         s/iter  speed-up   mem GiB  mem saved      wall h
DP       0.0046     1.00x      2.41       0.0%        0.03
SP       0.0024     1.95x      1.98      17.5%        0.01
AMP      0.0041     1.13x      2.27       5.8%        0.02
SMP      0.0040     1.16x      2.28       5.4%        0.02
```

---

## 2. How it works (four steps)

![MP-Estimator flowchart](docs/estimator_flowchart.png)

*Workflow of the estimator. Run the cheap SP simulation first: if SP keeps the accuracy and physics of interest,
SP is the choice. Otherwise, the Nsight Compute profile of each kernel (D_r, T_r, F_r) and the local-frequency
distribution of the initial solution (which sets the SMP split) feed the per-kernel model inside the dashed box,
which predicts the AMP and SMP times. Vector original: `docs/estimator_flowchart.eps`.*

| step | script | input | output (`OUTPUT_DIR/`) |
|---|---|---|---|
| 1 | `mpest_step1_profile.py` | ncu logs of the DP run | `<case>_step1_kernels.txt`: per kernel `n_r, D_r, t_r, F_r` and the split `t_mem, t_fp, t_lat` |
| 2 | `mpest_step2_split.py` | split indicator (or a fixed split) | `<case>_step2_split.txt`: `NJ_split, N64, N32` |
| 3 | `mpest_step3_scan.py` | source code **or** a per-kernel table | `<case>_step3_scan.txt`: `rho_SP, rho_AMP, sigma64/32, conversions`, memory per strategy |
| 4 | `mpest_step4_estimate.py` | steps 1–3, target GPU | `<case>_<GPU>_estimate.txt`: time, speed-up, wall time, memory |

`mpest_run.py` runs all four; each script also runs on its own (`python3 mpest_step3_scan.py <case>`).

**Step 1.** For every kernel *r* of one timed iteration (n_r launches, D_r DRAM bytes, t_r duration, F_r FP64 FLOP):

```
t_mem = D_r / (BW·eta)        t_fp = (F_r − F_tc)/P64 + F_tc/P64tc        t_lat = t_r − max(t_mem, t_fp)   (≥ 0)
eta   = max over kernels longer than 0.5 ms of (D_r/t_r)/BW               (achievable fraction of peak bandwidth)
```

`P64 = 2·(FP64 FMA/clk/SM)·SMs·clock`. `F_tc` is the FLOP count of FP64 tensor-core (DMMA) instructions, as in cuBLAS DGEMM.

**Step 4.** Each kernel is rebuilt for each strategy on the target GPU. Here σ is the share of the kernel's
work in a sub-domain, ρ the ratio of its DRAM bytes to the DP kernel's, and *k* = (SMs·clock)_profile / (SMs·clock)_target:

```
mem = σ·ρ·t_mem·BW_prof/BW_tgt     ar = σ·(F_r − F_tc)/P + σ·F_tc/Ptc     lat = σ·t_lat·k   (+ σ·cvt/C for AMP)
DP, SP, AMP:  t = max(mem, ar) + lat
SMP:          t = max(mem64 + mem32, ar64 + ar32) + (max(lat64, lat32) if both fit on the GPU at once else lat64 + lat32)
T = Σ n_r·t_r  (≥ launches·T_LAUNCH);  SMP adds RK_STAGES·(2·T_LAUNCH + halo bytes/(BW·eta))
memory = persistent + transient + context
```

cuBLAS GEMMs keep their profiled efficiency (their residual scales with the arithmetic time).

---

## 3. What you need for your own code

### 3.1 Two Nsight Compute logs of the all-FP64 build (text output)

Profile a stretch of the time loop that holds **at least two whole iterations** (skip the start-up with `--launch-skip`):

```bash
# bytes + time
ncu --metrics dram__bytes.sum,gpu__time_duration.sum \
    --launch-skip 2000 --launch-count 600 ./my_solver_dp > dp_bytes.log
# FP64 instruction counts (+ DMMA if the code calls DGEMM; the metric name depends on the GPU, see below)
ncu --metrics sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum,sm__sass_thread_inst_executed_op_dfma_pred_on.sum \
    --launch-skip 2000 --launch-count 600 ./my_solver_dp > dp_ai.log
```

| GPU (compute capability) | DMMA metric to add to the second command |
|---|---|
| A100, H100, H200 (8.0, 9.0) | `sm__inst_executed_pipe_tensor_op_dmma.sum` |
| B200 (10.0) | `sm__inst_executed_pipe_tensor_subpipe_dmma.sum` |
| RTX PRO Blackwell (12.0) | `sm__inst_executed_pipe_fp64_op_dmma.sum` |
| any | `sass__inst_executed_per_opcode` with `--print-metric-instances details` (the `DMMA:` count is read) |

Run on the GPU you name in `PROFILE_GPU`; step 1 stops if the log's `CC x.y` doesn't match it.
Profile with the same grid and input you want predictions for. `DP_MEASURED_S` (the measured s/iteration
of an unprofiled run) rescales the ncu durations, which are inflated by ncu's clock control and cache flushes.

**Finding one iteration.** Step 1 needs to know which launches make up one timed iteration:
- *marker mode*: `ITER_OUTSIDE` lists the routines launched outside the timed iteration, such as statistics
  or output written every iteration, and `ITER_STAGE_KERNEL` names a routine launched exactly once per
  sub-step (`RK_STAGES` times per iteration). The iteration is the run of launches between two passes
  through the `ITER_OUTSIDE` routines.
- *count mode*: `LOG_ITERATIONS = N` when the log holds exactly N whole iterations and nothing else.
  Launch counts are divided by N.

A *routine* is the kernel name without its trailing `_<number>`. For example, NVHPC names OpenACC
kernels `<routine>_<line>`. Other kernels (CUDA, libraries) are their own routine.

### 3.2 The SMP split (step 2)

SMP needs to know which planes along one grid direction (`SPLIT_DIM`) stay in FP64. Give one of:
- `SPLIT_FILE` in **text** (`SPLIT_FORMAT = 'text'`): two columns per line, plane index `j` (1…NJ) and the
  maximum over that plane of an indicator that is large where FP64 is needed (e.g. log10 of the strain-rate
  magnitude). With `SPLIT_CUTOFF`, the split is the first plane whose value is below the cutoff.
- `SPLIT_FILE` as a **Fortran unformatted** 3D field (`SPLIT_FORMAT = 'fortran'`), little-endian sequential:
  record 1 = `nblocks` (int32), record 2 = `NI NJ NK 1` per block (int32), then one record per block with
  the field (real32 or real64, i fastest, then j, then k). The plane maximum over i and k is taken.
- `NJ_SPLIT` alone (no file): a fixed split plane.

`NJ_GHOST` is the number of ghost planes each sub-domain carries at the split.

### 3.3 What each kernel touches (step 3): source scan or table

**`SCAN_MODE = 'fortran'`** (OpenACC Fortran built with NVHPC). Provide four source folders:

| key | content |
|---|---|
| `DP_DIR` | the DP source. `DP_REAL` is the default `real` size (8 when built with `-r8`). SP is assumed to be the same source with `SP_REAL = 4`; set `SP_DIR` if SP is a separate source. |
| `AMP_DIR` | the AMP source: same code, with the arrays kept in FP32 declared `real(4)` |
| `SMP_FP64_DIR`, `SMP_FP32_DIR` | the two SMP sub-domain sources. Routines are named `<SMP_FP64_PREFIX><routine>` and `<SMP_FP32_PREFIX><routine>`, and arrays are sized with `SPLIT_DIM` |

The scanner reads declarations, `allocate(...)` statements with the IF blocks around them,
`!$acc [enter] data` clauses (arrays that live on the GPU), derived types (skipped), and the loop nest of each
kernel `<routine>_<line>`, which starts at that source line. It evaluates bounds and conditions with
`PARAMS`. **Put in `PARAMS` every variable that sizes arrays or loops, or switches code on or off** (grid
sizes, model flags), under the names the source uses. A name missing from `PARAMS` counts as 0 in
`allocate` conditions, so an array allocated under `if (flag .eq. 1)` is left out unless `flag = 1`. If the source writes sizes as expressions the
evaluator can't see (e.g. `ni(blk)`), map them with `EXPR_SUBS = [(r'\bni\(\w+\)', 'nx'), ...]`
(regexes applied to the lower-case text).

**`SCAN_MODE = 'table'`** (any code: CUDA, HIP, Kokkos, OpenMP, …). Write `KERNEL_TABLE`, one row per kernel name of step 1:

```
# columns: kernel jdep rho_SP rho_AMP cvt_AMP trips
compute_rhs_61   1  0.5  0.75  121615200  30403800
```

| column | meaning |
|---|---|
| `jdep` | 1 if the kernel loops over `SPLIT_DIM` (its work divides between the SMP sub-domains), else 0 |
| `rho_SP` | DRAM bytes of the FP32 kernel / DRAM bytes of the FP64 kernel (0.5 if every array halves; more if it reads integer arrays) |
| `rho_AMP` | the same ratio for the AMP kernel |
| `cvt_AMP` | FP32↔FP64 conversions per launch in AMP (iterations × references to arrays stored in FP32) |
| `trips` | loop iterations (threads) per launch. Optional, 0 if unknown; SMP then assumes the two halves don't overlap |

Set `MEMORY_MIB = {'DP': (persistent, transient), 'SP': ..., 'AMP': ..., 'SMP': ...}` in MiB. *Persistent* is
arrays resident on the GPU; *transient* is the largest scratch allocated while a kernel runs. The rows can
come from a short script over your own code. `example/kernels_table.txt` holds the values the source
scan gives for RK3D, so both modes print the same estimate.

### 3.4 The case config: `estimator_cfg.py`

A Python file of `UPPER_CASE = value` lines in the case folder. Relative paths are taken from its folder.
Every key, with its default, is in `DEFAULTS` in `mpest_common.py`. The ones you will usually set:

| key | example | meaning |
|---|---|---|
| `CASE_NAME` | `'rk3d'` | prefix of the output files |
| `PROFILE_GPU` | `'A100-80GB-PCIe'` | GPU of the logs: a name from `GPUS` in `mpest_common.py`, or `'custom'` |
| `TARGET_GPU` | `'H100-SXM'` | GPU to predict for (default: `PROFILE_GPU`) |
| `CUSTOM_PROFILE_GPU`, `CUSTOM_TARGET_GPU` | `dict(bw=1008, sms=128, clock=2.52, cc='8.9', mem=24)` | GB/s, SM count, boost GHz, compute capability, GiB |
| `PARAMS` | `dict(nx=256, ny=192, nz=128, use_sponge=0)` | case parameters (grid sizes, flags) |
| `GRID_DIMS`, `SPLIT_DIM`, `NBLOCKS` | `('nx','ny','nz')`, `'ny'`, `1` | grid size names, SMP split direction, number of grid blocks of that size |
| `RK_STAGES` | `3` | sub-steps per iteration |
| `BYTES_LOG`, `AI_LOG` | `'dp_bytes.log'` | ncu logs (§3.1) |
| `ITER_OUTSIDE`, `ITER_STAGE_KERNEL` / `LOG_ITERATIONS` | `'write_statistics'`, `'update_solution'` | how to find one iteration (§3.1) |
| `DP_MEASURED_S` | `0.146` | measured DP s/iteration (optional) |
| `SPLIT_FILE`, `SPLIT_FORMAT`, `SPLIT_CUTOFF` / `NJ_SPLIT`, `NJ_GHOST` | | SMP split (§3.2) |
| `SCAN_MODE` + its keys | `'fortran'` | step 3 (§3.3) |
| `AMP_GEMM` | `'sgemm'` | precision of AMP cuBLAS GEMMs. In Fortran mode the default is detected (`cublasSgemm` in the AMP source → `sgemm`) |
| `NSTEPS` | `20000` | iterations of a full run (wall time in the output) |
| `DP_PEAK_MEM_MIB` / `CTX_MIB` | `25642` / `1600` | measured DP peak memory (sets the context size), or the context size directly |
| `HALO_VARS`, `HALO_BYTES` | `5`, `12` | values per ghost point exchanged across the split, bytes per value |
| `T_LAUNCH` | `5e-6` | kernel launch latency, s |

### 3.5 A GPU that is not in the table

Add a line to `GPUS` in `mpest_common.py`: `'Name': (DRAM GB/s, SMs, boost GHz, 'cc', memory GiB)`. If its
compute capability is new, add it to `CC_RATE` (FP64 FMA, FP32 FMA and FP64-conversion throughput per SM per clock,
plus the maximum resident threads per SM, from the CUDA C++ Programming Guide) and, if it has fast FP64 tensor
cores, to `TC64`. Or use `'custom'` with `CUSTOM_PROFILE_GPU` / `CUSTOM_TARGET_GPU`.

---

## 4. Output

`<case>_<GPU>_estimate.txt` has the target GPU's rates in its header, then one row per strategy:

```
# columns: strategy T_s speedup wall_h persistent_MiB transient_MiB mem_MiB mem_GiB mem_saving_pct fits_target
```

followed by the predicted time per launch of every kernel in each strategy (`#K` lines). The step 1–3 files are
plain text with `# key = value` headers. Step 3 lists kernels it could not find in the source (`unmapped`);
those get `rho_SP = 0.5`, `rho_AMP = 1`. Check them, or switch to table mode.

## 5. Accuracy and limits

- Profile on the target GPU when you can. Cross-GPU predictions scale the latency part with SMs·clock and assume
  the same achievable bandwidth fraction and cache behaviour, so expect larger errors (step 4 prints a warning).
- The model is per kernel: DRAM traffic, FP64/FP32 throughput, conversions and a latency remainder. It doesn't
  model cache-size changes between FP64 and FP32 data, register pressure or occupancy changes beyond that
  remainder, or host–device transfers inside the time loop.
- The source scanner is a pattern reader for Fortran 90 with OpenACC, not a compiler: unusual constructs
  (preprocessor-generated loops, pointer remapping, arrays passed with a different shape) may be missed.
  Check `unmapped`, `trips` and `converted_arrays` in the step 3 output.

## 6. Files

```
mpest_common.py            GPU table, config defaults and loader
mpest_step1_profile.py     step 1
mpest_step2_split.py       step 2
mpest_step3_scan.py        step 3 (fortran / table)
mpest_step4_estimate.py    step 4
mpest_run.py               runs steps 1-4
test_example.py            runs the RK3D example and compares with example/expected*/
example/                   synthetic RK3D case (configs, logs, indicator, sources, expected outputs)
docs/                      estimator flowchart (PNG for the README, EPS original)
```

## 7. How to cite

If you use MP-Estimator, please cite:

> <AUTHORS>, "<TITLE>", <JOURNAL>, <YEAR>. DOI: <DOI>

```bibtex
@article{<KEY>,
  author  = {<AUTHORS>},
  title   = {<TITLE>},
  journal = {<JOURNAL>},
  year    = {<YEAR>},
  doi     = {<DOI>}
}
```

## License

MIT; see `LICENSE`.
