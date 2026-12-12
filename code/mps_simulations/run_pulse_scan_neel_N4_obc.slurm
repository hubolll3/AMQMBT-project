#!/bin/bash
#SBATCH --job-name=pairloss_pulse_N4_obc
#SBATCH --array=0-8
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=1G
#SBATCH --time=06:00:00
#SBATCH --output=pairloss_pulse_N4_obc_%A_%a.out
#
# OPEN-boundary counterpart of run_pulse_scan_neel_N4.slurm (identical settings,
# so compare_boundaries.py can pair every pulse length with its ring run).
# Square loss-pulse scan for the Neel state, N=4, open boundaries, D=16 (exact):
# gamma=10 for PULSE_START <= t < PULSE_START + T_pulse, gamma=0 otherwise.
# Each array task runs 1000 trajectories, the deterministic no-loss branch and
# all PDF plots (pulse window shaded on every plot).
#
#   tasks 0-7: T_pulse = 5, 10, 15, 20, 25, 30, 35, 40
#   task 8:    constant loss (reference for the scan)
#
# The grey reference lines in the plots are the analytic constant-loss
# limits of the open chain (P(n) = [1/6, 1/2, 1/3] for N=4).  dt=0.01 with
# records every 5 steps, as in the ring scan.  Each task takes roughly 1 h on
# 8 cores.
#
# Multi-pulse mode: PULSE_PATTERNS="0-5,10-15 0-5,20-25 ..." (one pattern per task;
# set --array=0-<n-1>; no constant-loss task in this mode).
# Overrides: PULSE_START (default 0), NTRAJ, DT, MEASURE_EVERY, TMAX, SEED, BOUNDARY, D,
#            PULSE_DURATIONS (space-separated list; adjust --array to match).

set -euo pipefail
module load stack/2024-06 python/3.12.8

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"

read -r -a DURATIONS <<< "${PULSE_DURATIONS:-5 10 15 20 25 30 35 40}"
# PULSE_PATTERNS (space-separated) switches to multi-pulse runs, one pattern per
# task, each pattern a comma-separated list of windows, e.g. "0-5,10-15 0-5,20-25".
read -r -a PATTERNS <<< "${PULSE_PATTERNS:-}"
TASK=${SLURM_ARRAY_TASK_ID:-0}

N=4
INITIAL=neel
D=${D:-16}
NTRAJ=${NTRAJ:-1000}
# Open chain: dt=0.05 is safe (its dark states are SU(2)-protected in every Trotter
# step; only ~1% early-rate error).  Recording every step gives the same 0.05 time
# grid as the ring runs (dt=0.01, every 5th step), so compare_boundaries.py pairs them.
DT=${DT:-0.05}
MEASURE_EVERY=${MEASURE_EVERY:-1}
TMAX=${TMAX:-120}
SEED=${SEED:-12345}
BOUNDARY=${BOUNDARY:-obc}
PULSE_START=${PULSE_START:-0}

JOB_TAG=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}
SCAN_DIR="results/pulse_scan_${INITIAL}_N${N}_${BOUNDARY}_D${D}_T${TMAX}_traj${NTRAJ}_job${JOB_TAG}"

if [ "${#PATTERNS[@]}" -gt 0 ]; then
    SCAN_DIR="results/multipulse_scan_${INITIAL}_N${N}_${BOUNDARY}_D${D}_T${TMAX}_traj${NTRAJ}_job${JOB_TAG}"
    if [ "$TASK" -lt "${#PATTERNS[@]}" ]; then
        PATTERN=${PATTERNS[$TASK]}
        LOSS_ARGS=(--loss-profile pulse --pulses "$PATTERN")
        RUN_DIR="${SCAN_DIR}/pulses_${PATTERN//,/+}"
    else
        echo "Array index $TASK has no pulse pattern (only ${#PATTERNS[@]} patterns)."; exit 1
    fi
elif [ "$TASK" -lt "${#DURATIONS[@]}" ]; then
    T_PULSE=${DURATIONS[$TASK]}
    LOSS_ARGS=(--loss-profile pulse --pulse-start "$PULSE_START" --pulse-duration "$T_PULSE")
    RUN_DIR="${SCAN_DIR}/pulse_start${PULSE_START}_length${T_PULSE}"
elif [ "$TASK" -eq "${#DURATIONS[@]}" ]; then
    LOSS_ARGS=(--loss-profile constant)
    RUN_DIR="${SCAN_DIR}/constant_loss"
else
    echo "Array index $TASK has no pulse length (only ${#DURATIONS[@]} + 1 tasks)."; exit 1
fi
mkdir -p "$RUN_DIR"
WORKERS=${SLURM_CPUS_PER_TASK:-16}

COMMON=(--N "$N" --D "$D" --initial "$INITIAL" --dt "$DT" --measure-every "$MEASURE_EVERY" --tmax "$TMAX"
        --boundary "$BOUNDARY" "${LOSS_ARGS[@]}")

echo "== $(date)  task ${TASK}: ${LOSS_ARGS[*]} -> ${RUN_DIR}"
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
