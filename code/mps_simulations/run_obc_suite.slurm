#!/bin/bash
#SBATCH --job-name=pairloss_obc
#SBATCH --array=0-4
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --output=pairloss_obc_%A_%a.out
#
# OPEN-boundary pair-loss MPS suite, the counterpart of run_pbc_suite.slurm
# with identical settings (same D, dt, tmax, trajectories and seed), so that
# the two can be compared with compare_boundaries.py.  Trajectories,
# deterministic no-loss branch and all PDF plots for
#
#   task 0: Neel    N=2  D=16   (identical to the ring: N=2 has a single bond)
#   task 1: Neel    N=4  D=16   (exact)
#   task 2: Neel    N=6  D=64   (exact)
#   task 3: Neel    N=8  D=128
#   task 4: singlet N=8  D=128
#
# 1000 trajectories, observables recorded every 0.05,
# tmax=120, constant loss (gamma=U=10, t=1).  On the open chain the only dark
# states are the maximal-spin ones (checked in every sector up to N=8), so the
# plotted long-time limits are the analytic SU(2) predictions.  Default
# dt=0.05 recorded every step (the ring uses dt=0.01 recorded every 5th step:
# same 0.05 time grid): the open chain has no interference-protected dark
# states for the Trotter splitting to break, and dt=0.05 costs only ~1% in the
# early decay rates.  Set DT=0.01 MEASURE_EVERY=5 for identical settings.
# With no swap gates and 5x fewer steps it is ~10x cheaper than the ring.
# To reproduce the earlier open-chain production runs use D=48 DT=0.05 MEASURE_EVERY=1.
#
# Overrides (sbatch --export=ALL,VAR=value,...):
#   SUITE_CASES, NTRAJ, DT, MEASURE_EVERY, TMAX, SEED, BOUNDARY (pbc|obc), D (same D for every task),
#   LOSS_PROFILE (constant|pulse), PULSE_START, PULSE_DURATION
# e.g. sbatch --export=ALL,LOSS_PROFILE=pulse,PULSE_DURATION=5 run_pbc_suite.slurm

set -euo pipefail
module load stack/2024-06 python/3.12.8

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"

# SUITE_CASES overrides the five cases, e.g. "neel 2;neel 4;neel 6;neel 8;singlet 6"
# (keep five entries or adjust --array).
IFS=';' read -r -a CASES <<< "${SUITE_CASES:-neel 2;neel 4;neel 6;neel 8;singlet 8}"
read -r INITIAL N <<< "${CASES[${SLURM_ARRAY_TASK_ID:-0}]}"

NTRAJ=${NTRAJ:-1000}
# Open chain: dt=0.05 is safe (its dark states are SU(2)-protected in every Trotter
# step; only ~1% early-rate error).  Recording every step gives the same 0.05 time
# grid as the ring runs (dt=0.01, every 5th step), so compare_boundaries.py pairs them.
DT=${DT:-0.05}
MEASURE_EVERY=${MEASURE_EVERY:-1}
TMAX=${TMAX:-120}
# Each (state, N) gets its own seed, so different runs do not share random numbers
# (OBC and PBC runs of the same case share it, which makes their comparison less noisy).
if [ "$INITIAL" = "singlet" ]; then SEED_OFFSET=517; else SEED_OFFSET=0; fi
SEED=${SEED:-$((12345 + 1009 * N + SEED_OFFSET))}
BOUNDARY=${BOUNDARY:-obc}
LOSS_PROFILE=${LOSS_PROFILE:-constant}
if [ -z "${D:-}" ]; then
    case "$N" in
        2|4) D=16 ;;
        6)   D=64 ;;
        *)   D=128 ;;
    esac
fi

LOSS_ARGS=(--loss-profile "$LOSS_PROFILE")
LOSS_TAG=""
if [ "$LOSS_PROFILE" = "pulse" ]; then
    : "${PULSE_DURATION:?set PULSE_DURATION for LOSS_PROFILE=pulse}"
    PULSE_START=${PULSE_START:-0}
    LOSS_ARGS+=(--pulse-start "$PULSE_START" --pulse-duration "$PULSE_DURATION")
    LOSS_TAG="_pulse${PULSE_START}+${PULSE_DURATION}"
fi

JOB_TAG=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}
RUN_DIR="results/${BOUNDARY}_${INITIAL}_N${N}_D${D}_T${TMAX}_dt${DT}_traj${NTRAJ}${LOSS_TAG}_job${JOB_TAG}"
mkdir -p "$RUN_DIR"
WORKERS=${SLURM_CPUS_PER_TASK:-16}

COMMON=(--N "$N" --D "$D" --initial "$INITIAL" --dt "$DT" --measure-every "$MEASURE_EVERY" --tmax "$TMAX"
        --boundary "$BOUNDARY" "${LOSS_ARGS[@]}")

echo "== $(date)  task ${SLURM_ARRAY_TASK_ID:-0}: ${INITIAL} N=${N} D=${D} ${BOUNDARY} ${LOSS_PROFILE} -> ${RUN_DIR}"
python -u validate_pair_loss_mps.py > "$RUN_DIR/preflight_validation.json"
tail -n 1 "$RUN_DIR/preflight_validation.json"

echo "== $(date)  stochastic trajectories"
python -u simulate_pair_loss_mps.py "${COMMON[@]}" --N-traj "$NTRAJ" --seed "$SEED" \
    --workers "$WORKERS" --run-dir "$RUN_DIR"

echo "== $(date)  deterministic no-loss branch"
python -u simulate_no_loss_mps.py "${COMMON[@]}" --run-dir "$RUN_DIR"

echo "== $(date)  plots (analytic long-time limits on the open chain)"
OMP_NUM_THREADS=$WORKERS OPENBLAS_NUM_THREADS=$WORKERS MKL_NUM_THREADS=$WORKERS \
    python -u analyse_pair_loss_mps.py --run-dir "$RUN_DIR"
echo "== $(date)  done: $RUN_DIR"
