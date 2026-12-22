# MP-Estimator case config: the same RK3D case, table mode (no source scan), as for a CUDA/Kokkos/OpenMP code.
# Run from the MP-Estimator folder:  python3 mpest/run.py example/estimator_cfg_table.py

CASE_NAME = 'rk3d_table'
PROFILE_GPU = 'A100-80GB-PCIe'
OUTPUT_DIR = 'results_table'

PARAMS = dict(nx=256, ny=192, nz=128)
GRID_DIMS = ('nx', 'ny', 'nz')
SPLIT_DIM = 'ny'
RK_STAGES = 3

BYTES_LOG = 'rk3d_dp_bytes.log'
AI_LOG = 'rk3d_dp_ai.log'
LOG_ITERATIONS = None               # marker mode as in estimator_cfg.py (count mode would need whole iterations)
ITER_OUTSIDE = 'write_statistics'
ITER_STAGE_KERNEL = 'update_solution'

SPLIT_FILE = 'rk3d_indicator.txt'
SPLIT_CUTOFF = 0.0

SCAN_MODE = 'table'
KERNEL_TABLE = 'kernels_table.txt'  # per kernel: jdep rho_SP rho_AMP cvt_AMP [trips]
MEMORY_MIB = {                      # (persistent, transient) GPU memory of each strategy, MiB
    'DP':  (816.0, 48.0),
    'SP':  (408.0, 24.0),
    'AMP': (672.0, 48.0),
    'SMP': (690.6, 40.6),
}

NSTEPS = 20000
