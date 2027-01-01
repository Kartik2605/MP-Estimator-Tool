# MP-Estimator config of the half-channel case. Run from the repository root:  python3 mpest/run.py channel
# To estimate for another GPU you profiled, change `gpu` (a name from GPUS in mpest/common.py).
gpu = 'RTX6000-Ada'                 # e.g. 'V100-PCIe-32GB'

CASE_NAME = 'channel'
PROFILE_GPU = gpu
OUTPUT_DIR = '../results/estimates/' + gpu

PARAMS = dict(nx=256, ny=256, nz=256)          # same grid as input.nml of the profiled run
GRID_DIMS = ('nx', 'ny', 'nz')
SPLIT_DIM = 'ny'
RK_STAGES = 3

BYTES_LOG = '../results/logs/' + gpu + '/dp_bytes.log'    # written by profile_gpu.sh
AI_LOG = '../results/logs/' + gpu + '/dp_ai.log'
ITER_OUTSIDE = 'write_statistics,save_old'     # launched outside the RK timer, as in channel_main.F90
ITER_STAGE_KERNEL = 'update_solution'

NJ_SPLIT = 128                                 # planes 1 to 128 in FP64: same value as nj_split in input.nml
# To get the split from a developed FP64 run instead, replace NJ_SPLIT by:
# SPLIT_FILE = 'log_omega_max.txt'
# SPLIT_CUTOFF = 0.5                           # planes below this go to FP32
NJ_GHOST = 1                                   # second-order scheme: one ghost layer

SCAN_MODE = 'fortran'
DP_DIR = 'SP_DP'
AMP_DIR = 'AMP'
