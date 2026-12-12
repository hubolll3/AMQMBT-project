#!/bin/bash
#SBATCH --job-name=dsf_scan
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --time=04:00:00
#SBATCH --output=dsf_scan_%j.out
#
# Time-resolved exact spectral-function scan of the pair-loss Hubbard chain.
# Default: N=4, initial states neel, singlet, dicke (one subfolder each),
# 21 x 21 (U, gamma) grid, reference times t0 = 0,10,20,30,40.
#   N=4 : ~1-2 core-seconds per (U,gamma) point for all 5 t0 together
#         -> ~30 core-minutes for all three initial states (a few min on 16 cores).
#   N=6 : ~5-15 core-minutes per point; set N=6 and raise --time.
# Resubmit with RESUME=1 to continue from the checkpoints.
# Override from the command line, e.g.
#   INITIAL=neel T0=0,5,10,20,40 sbatch run_dissipative_spectral_function.slurm

module load stack/2024-06 python/3.12.8   # same stack as the group's other jobs

# One BLAS thread per worker process: without this, workers x cores threads
# oversubscribe the node and the scan runs ~100x slower.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

N=${N:-6}
INITIAL=${INITIAL:-neel,singlet,dicke}
T0=${T0:-0,0.5,1,1.5,2,5}
OUT=${OUT:-spectral_scan_N${N}}
EXTRA=""
if [ "${RESUME:-0}" = "1" ]; then EXTRA="--resume"; fi

python -u dissipative_spectral_function.py \
    --N "$N" --initial "$INITIAL" --t0 "$T0" \
    --U-values 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20 \
    --gamma-values 0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10 \
    --eta 0.1 --omega-max 16 --n-omega 1601 --bc auto \
    --workers "${SLURM_CPUS_PER_TASK:-8}" --threads-per-worker 1 \
    --checkpoint-every 20 \
    --output-dir "$OUT" $EXTRA
