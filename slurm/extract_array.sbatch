#!/bin/bash
# Feature extraction as a job array. Submit from the repository root:
#   export CONFIG=configs/compare_brain.yaml MANIFEST=data/brain/manifest.csv WORK=runs/brain
#   export N_SHARDS=20
#   sbatch --array=1-20 slurm/extract_array.sbatch
# Repeat single failed shards with the same variables: sbatch --array=3,7 slurm/...
# Add your site's partition/account, e.g. sbatch -p <partition> -A <account> ...
#SBATCH --job-name=roi-extract
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%A_%a.log
set -euo pipefail
: "${CONFIG:?}" "${MANIFEST:?}" "${WORK:?}" "${N_SHARDS:?}"
source "${VENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Compiled code goes to node-local storage: parallel jobs must not share it.
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
roi-complexity shard "$CONFIG" "$MANIFEST" "${SLURM_ARRAY_TASK_ID}/${N_SHARDS}" \
    --out "$WORK/shards" --jobs "$SLURM_CPUS_PER_TASK"
