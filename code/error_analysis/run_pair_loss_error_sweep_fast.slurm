#!/bin/bash
#SBATCH --job-name=pairloss-error-fast
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --output=pairloss-error-%j.out
#SBATCH --error=pairloss-error-%j.err

# Default sweep (N=4, Neel, tmax=20, D=8, dt=0.1, 500 base trajectories, grid 250..1000)
# needs roughly 3-6 minutes on 16 cores; the 1 h limit is only a safety margin.
#
# The script writes every finished chunk of trajectories to disk. If the job is ever
# killed (time limit, node failure), simply submit THE SAME COMMAND again: it resumes.
#
# Extra options can be passed through SWEEP_ARGS, e.g.
#   SWEEP_ARGS="--ntraj 2000" sbatch run_pair_loss_error_sweep_fast.slurm     # grid 1000..4000
#   SWEEP_ARGS="--with-n2" sbatch run_pair_loss_error_sweep_fast.slurm        # add N=2 dashed lines

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK}"
echo "Started: $(date)"

module load stack/2024-06 python/3.12.8

# one single-threaded BLAS per worker process
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SCRIPT="pair_loss_parameter_sweep_fast.py"
[[ -f "src/${SCRIPT}" ]] && SCRIPT="src/${SCRIPT}"

# shellcheck disable=SC2086
python -u "${SCRIPT}" --workers "${SLURM_CPUS_PER_TASK}" ${SWEEP_ARGS:-}

echo "Finished: $(date)"
