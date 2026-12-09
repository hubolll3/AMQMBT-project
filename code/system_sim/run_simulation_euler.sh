#!/bin/bash
#SBATCH --job-name=mps_pair_loss_sim
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --mem-per-cpu=2G
#SBATCH --output=logs/sim_%j.out
#SBATCH --error=logs/sim_%j.err

# Exit on error
set -e

# Create log directory if it doesn't exist
mkdir -p logs

# Load ETH Euler modules (adjust Python version or activate your conda/venv below if needed)
module load stack/2024-06 python/3.11.6
# source ~/venv/bin/activate

# Prevent BLAS/OpenMP oversubscription since Python multiprocessing spawns 1 worker per CPU
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "Running simulation on $(hostname) with $SLURM_CPUS_PER_TASK CPUs"

python3 simulate_pair_loss_mps.py \
    --N 8 \
    --D 16 \
    --N-traj 200 \
    --dt 0.05 \
    --tmax 40.0 \
    --t-hop 1.0 \
    --U 10.0 \
    --gamma 10.0 \
    --initial triplet \
    --svd-cutoff 1e-10 \
    --seed 12345 \
    --output-dir pair_loss_datasets \
    --workers "$SLURM_CPUS_PER_TASK"
