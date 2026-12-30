#!/bin/bash
# Profiles the FP64 build on this GPU: launches per time step, FP64 operations, DRAM bytes, kernel times, I and beta.
#
#   bash profile_gpu.sh <GPU name from mpest/common.py>        e.g.  bash profile_gpu.sh RTX6000-Ada
#
# Start it as a normal user. ncu itself is run with sudo if the GPU counters are restricted, so you may be asked for
# your password. Settings, if needed:  CUDA_VISIBLE_DEVICES=1 NCU=/path/to/ncu NSYS=/path/to/nsys bash profile_gpu.sh ...
#
# Output in ../results/logs/<GPU>/:
#   launch_summary.txt    launches per time step and the ncu window
#   dp_ai.log             ncu: FP64 add, mul, fma per launch    (AI_LOG of the estimator)
#   dp_bytes.log          ncu: DRAM bytes and time per launch   (BYTES_LOG of the estimator)
#   I_beta_summary.txt    I and beta, per kernel and in total
set -e
cd "$(dirname "$0")"
HERE=$PWD
GPU=${1:?usage: bash profile_gpu.sh <GPU name from mpest/common.py>}

# ---- for your own solver, change this block -------------------------------------------------------------------------
EXE=$PWD/channel_fp64
INPUT=$PWD/input.nml
set_steps() {                          # set_steps N: make the copy of the input file in the run folder do N time steps
  sed -E "s/^( *nsteps *= *)[0-9]+/\1$1/; s/^( *nskip *= *)[0-9]+/\11/; s/^( *nstat *= *)[0-9]+/\10/" "$INPUT" > input.nml
  grep -qE "^ *nsteps *= *$1\b" input.nml || { echo "could not set nsteps in $INPUT"; exit 1; }
}
# ---------------------------------------------------------------------------------------------------------------------
N1=5; N2=10                            # time steps of the two nsys runs
WARMUP=20                              # time steps to skip before the ncu window
STEPS=3                                # time steps in the ncu window

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
NCU=$(command -v "${NCU:-ncu}") || { echo "ncu not found: set NCU=/path/to/ncu"; exit 1; }
NSYS=$(command -v "${NSYS:-nsys}") || { echo "nsys not found: set NSYS=/path/to/nsys"; exit 1; }
[ -x "$EXE" ] || { echo "$EXE not found: compile it first"; exit 1; }
python3 - "$GPU" <<'PY'
import sys
sys.path.insert(0, '../mpest')
from common import GPUS
if sys.argv[1] not in GPUS:
    sys.exit('unknown GPU %s; choose from: %s' % (sys.argv[1], ', '.join(GPUS)))
PY
mkdir -p "../results/logs/$GPU"
OUT=$(cd "../results/logs/$GPU" && pwd)
RUN=$(mktemp -d)                       # the solver runs here, so your input and result files are not touched
trap 'rm -rf "$RUN"' EXIT
nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=name,driver_version,clocks.max.sm --format=csv | tee "$OUT/gpu.txt"
"$NCU" --version | tail -n 1 >> "$OUT/gpu.txt"

echo "1/4 launches per time step (nsys)"
cd "$RUN"
for N in $N1 $N2; do
  set_steps $N
  "$NSYS" profile -t cuda,openacc --sample=none --cpuctxsw=none -o prof_n$N --force-overwrite true "$EXE" > run_n$N.log 2>&1 ||
    { tail -n 20 run_n$N.log; exit 1; }
  "$NSYS" stats --report cuda_gpu_kern_sum --format csv -o prof_n$N prof_n$N.nsys-rep > /dev/null
done
awk -F, -v n1=$N1 -v n2=$N2 -v warm=$WARMUP -v steps=$STEPS '
FNR==1 { next }
{ gsub(/"/, ""); name=$NF; sub(/_gpu(__red)?$/, "", name); n=$3+0 }
FNR==NR { a[name]+=n; ta+=n; next }
{ b[name]+=n; tb+=n }
END {
  per = (tb-ta)/(n2-n1); setup = ta - n1*per
  if (per != int(per) || per < 1) { print "launches per time step = " per ": must be a whole number, check for kernels that do not run every step"; exit 1 }
  printf "launches per time step = %d\nsetup launches         = %d\n", per, setup
  printf "ncu window             = --launch-skip %d --launch-count %d   (%d steps after %d warm-up steps)\n\n", setup+warm*per, steps*per, steps, warm
  for (k in b) if (b[k] > a[k]) printf "%6d  %s\n", (b[k]-a[k])/(n2-n1), k | "sort -k1,1nr -k2"
}' prof_n${N1}_cuda_gpu_kern_sum.csv prof_n${N2}_cuda_gpu_kern_sum.csv > "$OUT/launch_summary.txt" || { cat "$OUT/launch_summary.txt"; exit 1; }
cat "$OUT/launch_summary.txt"
SKIP=$(sed -n 's/.*--launch-skip \([0-9]*\).*/\1/p' "$OUT/launch_summary.txt")
COUNT=$(sed -n 's/.*--launch-count \([0-9]*\).*/\1/p' "$OUT/launch_summary.txt")
set_steps $((WARMUP + STEPS + 5))

# sudo only if a normal user may not read the counters
SUDO=
"$NCU" --metrics dram__bytes.sum --launch-count 1 --kill yes "$EXE" > probe.log 2>&1 || true
if grep -q ERR_NVGPUCTRPERM probe.log; then
  echo "GPU counters are restricted: running ncu with sudo"
  SUDO="sudo env CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES PATH=$PATH LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
fi

run_ncu() {                            # run_ncu <log> <ncu options>; ncu returns an error code when it kills the solver
  local log=$1 n; shift
  $SUDO "$NCU" "$@" --launch-skip $SKIP --launch-count $COUNT --kill yes "$EXE" > "$log" 2>&1 || true
  grep -q ERR_NVGPUCTRPERM "$log" && { echo "no permission to read the GPU counters, even with sudo: see $log"; exit 1; }
  n=$(grep -c ', Context ' "$log" || true)
  [ "$n" = "$COUNT" ] || { echo "$log has $n launches instead of $COUNT:"; tail -n 20 "$log"; exit 1; }
}
echo "2/4 FP64 operations (ncu)"
run_ncu "$OUT/dp_ai.log" --metrics sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum,sm__sass_thread_inst_executed_op_dfma_pred_on.sum
echo "3/4 DRAM bytes and time (ncu)"
run_ncu "$OUT/dp_bytes.log" --clock-control none --cache-control none --metrics dram__bytes.sum,gpu__time_duration.sum

echo "4/4 I and beta"
cd "$HERE"
python3 - "$GPU" $STEPS <<'PY' | tee "$OUT/I_beta_summary.txt"
import collections, sys
sys.path.insert(0, '../mpest')
from common import GPUS
from kernel_profile import FLOP_KEYS, parse_ncu
gpu, steps = sys.argv[1], int(sys.argv[2])
bw = GPUS[gpu][0]*1e9
k = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])          # launches, FLOP, bytes, seconds
for r in parse_ncu('../results/logs/%s/dp_bytes.log' % gpu)[0]:
    v = k[r['name']]
    v[0] += 1; v[2] += r['dram__bytes.sum']; v[3] += r['gpu__time_duration.sum']
for r in parse_ncu('../results/logs/%s/dp_ai.log' % gpu)[0]:
    k[r['name']][1] += sum(w*r[m] for m, w in FLOP_KEYS.items())
print('# I = FP64 operations / DRAM bytes (dadd + dmul + 2 dfma);  beta = DRAM bytes / (peak bandwidth x time)')
print('# %s, peak bandwidth %g GB/s; values per time step, all kernels of the step' % (gpu, bw/1e9))
print('%-28s %8s %12s %12s %10s %8s %7s' % ('kernel', 'launches', 'FLOP', 'bytes', 'time_ms', 'I', 'beta'))
total = [sum(v[i] for v in k.values()) for i in range(4)]
for name, (n, f, b, t) in sorted(k.items(), key=lambda x: -x[1][3]) + [('TOTAL', total)]:
    print('%-28s %8g %12.4e %12.4e %10.4f %8.4f %7.4f' % (name, n/steps, f/steps, b/steps, 1e3*t/steps, f/b if b else 0, b/bw/t))
PY
echo "done: $OUT"
