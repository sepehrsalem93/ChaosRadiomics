# Reproducing the experiments

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt     # exact versions (Python 3.13)
pip install -e ".[dev]" --no-deps && pip install pytest ruff
pytest
```

Python 3.10 or newer works with `pip install -e ".[dev]"` alone, but then results
can differ slightly from the lock file.

## Experiments

Get the data first; see [DATASETS.md](DATASETS.md).

| # | Question | Command |
|---|---|---|
| 1 | 2020 paper as coded in MATLAB | `roi-complexity experiment configs/brain_2020.yaml data/brain/manifest.csv --out runs/brain_source` |
| 2 | 2020 paper as described, FCM masks | `roi-complexity experiment configs/brain_2020_text.yaml data/brain/manifest.csv --out runs/brain_text` |
| 3 | 2020 paper at its own sample size | `roi-complexity figshare data/brain/mat --subset 80 --out data/brain80.csv`, then 1 with `data/brain80.csv` |
| 4 | 2023 paper, 2020 functions, ORACM | `roi-complexity experiment configs/melanoma_2023.yaml data/ph2.csv --out runs/melanoma_source` |
| 5 | 2023 paper as described | `roi-complexity experiment configs/melanoma_2023_text.yaml data/ph2.csv --out runs/melanoma_text` |
| 6 | Enhanced features, ablation, baselines | set `positive` in `configs/enhanced.yaml`, then `roi-complexity experiment configs/enhanced.yaml data/brain/manifest.csv --out runs/enhanced` |
| 7 | Published against enhanced, brain | `roi-complexity experiment configs/compare_brain.yaml data/brain/manifest.csv --out runs/compare_brain` |
| 8 | Published against enhanced, skin | `roi-complexity experiment configs/compare_melanoma.yaml data/ph2.csv --out runs/compare_skin` |

External validation, PH2 to ISIC 2017 (both extracted with one configuration):

```bash
roi-complexity experiment configs/compare_melanoma.yaml data/ph2.csv --out runs/ph2
roi-complexity experiment configs/compare_melanoma.yaml data/isic2017/test.csv --out runs/isic2017
roi-complexity external configs/compare_melanoma.yaml \
    runs/ph2/features.csv runs/isic2017/features.csv --out runs/ph2_to_isic
```

`--features runs/x/features.csv` instead of a manifest repeats the evaluation
without extracting features again.

Before looking at classification results of experiments 2, 4 and 5, check
`segmentation_quality.csv`. Poor masks make all later numbers meaningless.

## SLURM

```bash
slurm/submit.sh configs/compare_brain.yaml data/brain/manifest.csv runs/brain 20 \
    -p PARTITION -A ACCOUNT
```

This submits 20 extraction jobs and an evaluation that starts when all have
finished. `VENV` names the virtual environment (default `.venv`). To repeat
single shards after a failure:

```bash
export CONFIG=... MANIFEST=... WORK=runs/brain N_SHARDS=20
sbatch --array=3,7 slurm/extract_array.sbatch     # then: sbatch slurm/evaluate.sbatch
```

`merge` refuses incomplete shards, shards of different configurations, and shards
older than a change of labels.

## What is deterministic

All random steps use `seed`. Rows are sorted by id before splitting, so the order
of the manifest does not matter. The same data, configuration, versions and
platform give identical files, whatever the number of jobs, except `run.json`,
`runtime.csv` and `runtime.md`, which contain timings. `run.json` records
versions, configuration and SHA-256 sums of the input.

## Time and memory

Extraction and evaluation times are written to `runtime.md`. Times for synthetic
data are in [VALIDATION_REPORT.md](VALIDATION_REPORT.md). The slowest parts are
nested feature selection (experiments 4 and 5) and tuning (6). To shorten a trial
run, lower `repeats`, or set `tune: false`.

## Protocols

| Protocol | Purpose | Leakage-safe |
|---|---|---|
| `historical` | Comparison with the papers | **No**, by design |
| `modern` | Performance estimates | Yes, if `group` identifies patients |

The two are written to separate files and separate report sections. Never quote a
historical number as performance.
