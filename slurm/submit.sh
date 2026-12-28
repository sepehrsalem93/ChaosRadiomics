#!/bin/bash
# Submit extraction and evaluation:
#   slurm/submit.sh configs/compare_brain.yaml data/brain/manifest.csv runs/brain 20 [sbatch options]
# The options (partition, account) go to both jobs. For options of one job only, set
# EXTRACT_OPTS or EVALUATE_OPTS, e.g. EVALUATE_OPTS="--mem=64G".
set -euo pipefail
[ $# -ge 4 ] || { echo "usage: $0 CONFIG MANIFEST WORKDIR N_SHARDS [sbatch options]" >&2; exit 1; }
export CONFIG=$1 MANIFEST=$2 WORK=$3 N_SHARDS=$4
shift 4
if compgen -G "$WORK/shards/*" > /dev/null; then
    echo "$WORK/shards is not empty; use a new folder" >&2; exit 1
fi
mkdir -p "$WORK/shards"
# shellcheck disable=SC2086  # the *_OPTS variables hold several words
job=$(sbatch --parsable --array="1-$N_SHARDS" "$@" ${EXTRACT_OPTS:-} slurm/extract_array.sbatch)
sbatch --dependency="afterok:${job%%;*}" --kill-on-invalid-dep=yes "$@" ${EVALUATE_OPTS:-} \
    slurm/evaluate.sbatch
