# MP-Estimator case config: the synthetic RK3D case (example/rk3d_source), source-scan mode.
# Run from the MP-Estimator folder:  python3 mpest/run.py example
# Every key, its meaning and its default: mpest/common.py (DEFAULTS) and README.md. Relative paths are from this folder.

CASE_NAME = 'rk3d'
PROFILE_GPU = 'A100-80GB-PCIe'      # GPU the ncu logs were taken on (a name from mpest/common.py GPUS, or 'custom')
TARGET_GPU = 'A100-80GB-PCIe'       # GPU to predict for; another GPU -> cross-GPU prediction (less accurate)
OUTPUT_DIR = 'results'

# Case parameters: every name the source uses in array/loop bounds and IF conditions that matter.
PARAMS = dict(nx=256, ny=192, nz=128, use_sponge=0)
GRID_DIMS = ('nx', 'ny', 'nz')      # grid sizes (names in PARAMS)
SPLIT_DIM = 'ny'                    # SMP splits the grid along this one
RK_STAGES = 3                       # sub-steps per iteration

# step 1: Nsight Compute logs of the all-FP64 run
BYTES_LOG = 'rk3d_dp_bytes.log'      # dram__bytes.sum, gpu__time_duration.sum
AI_LOG = 'rk3d_dp_ai.log'            # FP64 dadd/dmul/dfma counts
ITER_OUTSIDE = 'write_statistics'   # routine(s) launched outside the timed iteration
ITER_STAGE_KERNEL = 'update_solution'   # routine launched once per stage

# step 2: SMP split
SPLIT_FILE = 'rk3d_indicator.txt'    # plane j, max indicator over the plane
SPLIT_CUTOFF = 0.0                  # planes below this go to FP32
NJ_GHOST = 3

# step 3: source of each build
SCAN_MODE = 'fortran'
DP_DIR = 'rk3d_source/dp'            # built with -r8: default real = 8 bytes (DP_REAL); SP = same source, real = 4
AMP_DIR = 'rk3d_source/amp'          # rhs and visc declared real(4)
SMP_FP64_DIR = 'rk3d_source/smp_fp64'
SMP_FP32_DIR = 'rk3d_source/smp_fp32'
SMP_FP64_PREFIX = 'fp64_'           # SMP routine names: fp64_compute_rhs, fp32_compute_rhs, ...
SMP_FP32_PREFIX = 'fp32_'

# step 4
NSTEPS = 20000                      # iterations of a full run, for the wall time
HALO_VARS = 5                       # variables exchanged across the split (q has 5 components)
