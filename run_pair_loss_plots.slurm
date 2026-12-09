#!/bin/bash
#SBATCH --job-name=pairloss-plots
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --output=pairloss-plots-%j.out
#SBATCH --error=pairloss-plots-%j.err

set -euo pipefail

# Go to the project root (the directory from which sbatch was submitted).
cd "${SLURM_SUBMIT_DIR}"

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "Started: $(date)"

# Load Python on Euler.
module load stack/2024-06 python/3.12.8

# Use non-interactive rendering and avoid CPU oversubscription.
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Locate the plotting script either in src/ or in the project root.
if [[ -f "src/plot_pair_loss_parameter_sweep.py" ]]; then
    SCRIPT="src/plot_pair_loss_parameter_sweep.py"
elif [[ -f "plot_pair_loss_parameter_sweep.py" ]]; then
    SCRIPT="plot_pair_loss_parameter_sweep.py"
else
    echo "ERROR: plot_pair_loss_parameter_sweep.py was not found in src/ or project root."
    exit 1
fi

# Verify that at least one sweep dataset is present.
if [[ ! -d "pair_loss_parameter_sweep" ]]; then
    echo "ERROR: pair_loss_parameter_sweep/ directory not found."
    exit 1
fi

# Run the plotting script; it selects the latest sweep dataset by default.
echo "Running plotting script: ${SCRIPT}"
srun python -u "${SCRIPT}"

echo "Plotting finished: $(date)"
