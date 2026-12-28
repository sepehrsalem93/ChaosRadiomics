# Changelog

## 0.2.0

### Added
- Modes `brain_2020`, `melanoma_2023`, `enhanced`, `compare_brain` and
  `compare_melanoma` (`roi-complexity experiment`), with one configuration each
  and `_text` versions for the two papers.
- Published features in two variants, `source` and `text`.
- Segmentation: `fcm_threshold` with tumour selection, ORACM.
- Levenberg-Marquardt networks (`patternnet`, `feedforwardnet`, `fitnet`) and
  wrappers for MATLAB's SVM and k-NN settings.
- Feature selection with NSGA-II, GA, PSO and WWO.
- Historical protocols of both papers, kept apart from the leakage-safe one.
- Nested selection and tuning, ablation, paired differences, external
  validation, LaTeX tables, PDF figures, runtime and memory measurements.
- Loaders for PH2 and ISIC, count checks and subsets for figshare, download
  scripts, SLURM job arrays (`shard`, `merge`).
- METHODOLOGY_AUDIT, VALIDATION_REPORT, REPRODUCIBILITY, DATASETS, LIMITATIONS.

### Changed
- **Confidence intervals** of cross-validation are now corrected resampled
  t-intervals. The former group bootstrap was too narrow; it remains in the
  columns `*_boot_lo` and `*_boot_hi`.
- With two classes and no `positive` setting, a class named glioma, melanoma or
  malignant is now the positive one. Before, it was the last by alphabet.
- `legacy` features of masks with several regions use the largest region for
  every feature. Before, regions were mixed.
- `legacy` entropies use an exact counting method that is linear in the number of
  pixels. Values are unchanged.
- Infinite feature values are treated as missing.
- Rows are sorted by id before splitting. Results of 0.1.0 can differ if the
  manifest was not sorted.
- Missing groups, labels or duplicate ids stop the evaluation with an error.

### Fixed
- Two files with the same name in a dataset folder are an error, not a silent
  choice.

### Removed
- The MIT licence file added in 0.1.0. No licence has been chosen yet. The first
  commit in the Git history still contains it.

## 0.1.0

First Python port with the `run`, `extract`, `evaluate`, `segment`, `figshare`
and `demo` commands.
