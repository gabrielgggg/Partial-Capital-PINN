#!/bin/bash
#SBATCH --job-name=pcapital_gpinn
#SBATCH --account=PAS2493
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
mkdir -p logs results

module load python/3.12 cuda/12.4
# Activate your JAX-CUDA virtualenv, e.g.:
# source "$HOME/venvs/jax_cuda/bin/activate"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1

python src/run_all.py \
  --out results \
  --width 96 \
  --depth 4 \
  --seed 42 \
  --s1-steps 80 \
  --s1-n-int 16384 \
  --s2-iters 600,700,800 \
  --s2-n-ints 12288,16384,20480 \
  --s3-iters 800,1000 \
  --s3-n-ints 12288,16384 \
  --tag ascend_w96
