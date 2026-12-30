#!/bin/bash
# Measures the wall-clock time of the Runge-Kutta loop of all four builds. No sudo needed.
#   bash measure_time.sh <GPU name from mpest/common.py> [builds]     (default: fp64 fp32 amp smp)
#   e.g.  bash measure_time.sh RTX6000-Ada        bash measure_time.sh RTX6000-Ada smp
# Output: ../results/logs/<GPU>/rk_time_<build>.txt and run_<build>.log, and ../results/mean_profile_<build>.txt
set -e -o pipefail
cd "$(dirname "$0")"
GPU=${1:?usage: bash measure_time.sh <GPU name> [builds]}
shift
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
OUT=../results/logs/$GPU
mkdir -p "$OUT"
for b in ${@:-fp64 fp32 amp smp}; do   # one after the other: nothing else may run on the GPU
  ./channel_$b | tee "$OUT/run_$b.log"
  mv rk_time_$b.txt "$OUT/"
  mv mean_profile_$b.txt ../results/
done
grep mean_s "$OUT"/rk_time_*.txt
