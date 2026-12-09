#!/bin/bash
#SBATCH --job-name=pairloss-error
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --output=pairloss-error-%j.out
#SBATCH --error=pairloss-error-%j.err

set -euo pipefail

# Submit this job from the root of your pair-loss project directory.
cd "${SLURM_SUBMIT_DIR}"

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK}"
echo "Working directory: ${PWD}"
echo "Started: $(date)"

# Current Python module documented for Euler.
module load stack/2024-06 python/3.12.8

# One Python worker per allocated CPU. Prevent each worker's BLAS routines
# from spawning their own threads and oversubscribing the allocation.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Accept either the recommended src/ location or the project root.
if [[ -f "src/pair_loss_parameter_sweep_parallel.py" ]]; then
    SCRIPT="src/pair_loss_parameter_sweep_parallel.py"
elif [[ -f "pair_loss_parameter_sweep_parallel.py" ]]; then
    SCRIPT="pair_loss_parameter_sweep_parallel.py"
else
    echo "ERROR: cannot find pair_loss_parameter_sweep_parallel.py"
    exit 1
fi

# All results are written beneath ./pair_loss_parameter_sweep/ in this folder.
srun python -u "${SCRIPT}"

echo "Finished: $(date)"
