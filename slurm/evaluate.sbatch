#!/bin/bash
# Merge the shards and evaluate. Same variables as extract_array.sbatch:
#   sbatch --dependency=afterok:<array job id> slurm/evaluate.sbatch
#SBATCH --job-name=roi-evaluate
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail
: "${CONFIG:?}" "${MANIFEST:?}" "${WORK:?}"
source "${VENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
roi-complexity merge "$WORK/shards" "$MANIFEST" --out "$WORK/features.csv"
roi-complexity experiment "$CONFIG" --features "$WORK/features.csv" \
    --out "$WORK/results" --jobs "$SLURM_CPUS_PER_TASK"
