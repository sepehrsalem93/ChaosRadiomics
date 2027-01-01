# Validation report

Version 0.2.0. Development machine: Linux, 2 cores, no MATLAB, GNU Octave available.

## What this report does and does not show

**Shown:** the mathematics is implemented correctly for the cases below, the
original feature code is reproduced, the pipelines run from start to end, and the
leakage-safe protocol does not use test data for training.

**Not shown:** any performance on real images. No real dataset could be
downloaded here. All images used in this report are synthetic. These tests do not measure either study's accuracy.
See the separate [author report and study protocols](REPRODUCIBILITY.md#reproduction-record).

## Test suite

| Environment | Result |
|---|---|
| Python 3.13, versions of `requirements-lock.txt` | 136 passed, 2 skipped, 0 failed |
| Python 3.10, newest compatible versions | 136 passed, 2 skipped, 0 failed |
| macOS | Not run |

The 2 skipped cases are configuration files of the older `run` command, which the
experiment test does not apply to.

## Wavelet and PCA discrepancy: resolved

Version 0.1.0 could not confirm the wavelet block of `DWT_featurs.m`. The causes
of the earlier differences were:

1. **PCA.** Octave returns one component more than MATLAB when there are fewer
   rows than columns, and does not apply MATLAB's documented sign rule (largest
   loading positive). With both conventions applied, the loadings agree to 4e-15.
2. **Wavelet.** Octave has no `dwt2`. It was written independently from MATLAB's
   documentation, with its own derivation of the db4 filter (`tools/octave`), and
   agrees with PyWavelets. In addition, PyWavelets matches stored output of
   MATLAB R2012a, one-dimensional, to 2e-12.

All 24 features now agree end to end. What remains open: MATLAB's own 2-D
functions were not run, and the sign rule and component count are taken from its
documentation.

## Numbers from `tools/validate.py`

### Analytical systems

| Quantity | Computed | Theory | Error |
|---|---|---|---|
| Largest exponent, logistic map | 0.6926 | 0.6931 | 0.0005 |
| Same, Rosenstein | 0.6946 | 0.6931 | 0.0014 |
| Hénon map, first exponent | 0.4191 | 0.4190 | 0.0001 |
| Hénon map, second exponent | -1.5466 | -1.6230 | 0.0764 |
| Box counting, circle | 1.0058 | 1.0000 | 0.0058 |
| Box counting, Koch curve | 1.2697 | 1.2619 | 0.0079 |
| Higuchi, white noise | 2.0012 | 2.0000 | 0.0012 |
| Higuchi, Brownian motion | 1.5078 | 1.5000 | 0.0078 |
| Permutation entropy, white noise | 0.9999 | 1.0000 | 0.0001 |

### Original MATLAB functions in GNU Octave

| Case | Features | Largest relative error | Feature |
|---|---|---|---|
| 0 | 24 | 7.2e-11 | lyap_1 |
| 1 | 24 | 3.3e-11 | lyap_1 |
| 2 | 24 | 1.4e-11 | lyap_3 |
| 3 | 24 | 3.5e-11 | lyap_3 |
| 4 | 24 | 2.3e-12 | lyap_1 |

### Wavelet transform

Largest absolute difference from MATLAB R2012a `dwt`, db4, mode sym: 2.0e-12

### Stability

Median change over 12 synthetic objects, in units of the SD between objects.

| family | noise 1e-6 | noise 1% of SD | rotation 90° | mask -1 px | mask +1 px |
|---|---|---|---|---|---|
| brain_2020_source_nonlinear | 0.000 | 0.001 | 0.579 | 0.144 | 1.158 |
| brain_2020_source_texture | 0.000 | 0.000 | 0.788 | 0.424 | 0.630 |
| brain_2020_text_nonlinear | 0.000 | 0.000 | 0.347 | 0.366 | 0.416 |
| brain_2020_text_texture | 0.000 | 0.007 | 0.518 | 0.556 | 0.489 |
| contour | 0.000 | 0.000 | 0.043 | 0.532 | 0.281 |
| intensity | 0.000 | 0.023 | 0.000 | 0.065 | 21.069 |
| interior | 0.000 | 0.042 | 0.000 | 0.129 | 0.534 |
| melanoma_2023_source_nonlinear | 0.000 | 0.046 | 0.178 | 0.123 | 0.962 |
| melanoma_2023_source_texture | 0.000 | 0.000 | 0.746 | 0.423 | 0.619 |
| melanoma_2023_text_nonlinear | 0.000 | 0.000 | 0.085 | 0.165 | 0.151 |
| melanoma_2023_text_texture | 0.000 | 0.001 | 0.540 | 0.369 | 0.524 |
| shape | 0.000 | 0.000 | 0.000 | 0.156 | 0.159 |
| texture | 0.000 | 0.018 | 0.000 | 0.287 | 1.234 |

Change above 0.05 SD under *noise 1e-6*: `brain_2020_source_nonlinear.permen` (0.69), `melanoma_2023_source_nonlinear.permen` (0.69), `brain_2020_source_nonlinear.petrosian_fd` (0.09), `melanoma_2023_source_nonlinear.petrosian_fd` (0.09), `interior.permen` (0.07).

Under rotation, 69 published and 4 enhanced features change by more than 0.05 SD;
the largest is the skewness of the PCA loadings (1.58 SD). Run
`tools/validate.py` for the full list.

### Runtime, seconds per image

| Image side | Mask pixels | brain_2020 source | brain_2020 text | melanoma_2023 source | melanoma_2023 text | enhanced |
|---|---|---|---|---|---|---|
| 160 | 4233 | 0.01 | 0.03 | 0.01 | 0.03 | 0.47 |
| 320 | 16932 | 0.01 | 0.06 | 0.02 | 0.06 | 1.48 |
| 640 | 67728 | 0.04 | 0.12 | 0.05 | 0.13 | 3.40 |

Synthetic images, one core, after compilation.

## Independent checks of other parts

| Part | Check | Result |
|---|---|---|
| Boundary tracing | `bwboundaries` in Octave, 300 random masks | Identical |
| ApEn, SampEn, PermEn | Separate brute-force code, with ties | Within 9e-16 |
| GLCM | Separate loop and scikit-image | Identical |
| Network Jacobian | Finite differences | Within 4e-10 |
| Non-dominated sorting, crowding | Brute force, 200 populations | Identical |
| NSGA-II | Problem with a known exact front | Front found |
| GA, PSO, WWO | Exhaustive optimum, 10 seeds | Mean gap 0, 0.009, below 0.001 |
| Metrics and AUROC | scikit-learn | Identical |

The GA/PSO/WWO row was measured before a correction to the breaking step of WWO;
the test suite repeats a smaller version of it.

## Leakage

- A test records what reaches feature selection and tuning: exactly the training
  rows of each fold.
- Features that identify the patient, with random labels: balanced accuracy 0.48
  to 0.52 with splitting by patient, 0.67 to 0.98 with splitting by image.
- Pure noise: selecting features on all data first, as in the 2023 protocol,
  gives balanced accuracy clearly above chance; nested selection stays near 0.5
  (`test_global_selection_inflates_noise_and_nested_selection_does_not`).

## Confidence intervals

Share of 300 simulated datasets in which a nominal 95% interval contained the
true value (`tools/interval_coverage.py`):

| Groups | Signal | Metric | Corrected t | Group bootstrap |
|---|---|---|---|---|
| 20 | 1.5 | balanced_accuracy | 0.910 | 0.840 |
| 20 | 1.5 | auc | 0.860 | 0.780 |
| 40 | 0 | balanced_accuracy | 0.880 | 0.790 |
| 40 | 0 | auc | 0.833 | 0.773 |
| 40 | 1.5 | balanced_accuracy | 0.937 | 0.923 |
| 40 | 1.5 | auc | 0.900 | 0.853 |
| 100 | 1.5 | balanced_accuracy | 0.957 | 0.920 |
| 100 | 1.5 | auc | 0.933 | 0.890 |
| 230 | 1.5 | balanced_accuracy | 0.963 | 0.943 |
| 230 | 1.5 | auc | 0.963 | 0.937 |

The corrected t-interval is reported as the main interval. It is still too short
with few patients.

## End-to-end runs

Synthetic demonstration sets with 120 images of 40 "patients", shipped
configurations, 2 cores:

| Configuration | Extraction | Evaluation | Peak memory, main process |
|---|---|---|---|
| brain_2020 | 2 s | 5 s | 291 MB |
| melanoma_2023 | 33 s | 235 s | 303 MB |
| enhanced | 24 s | 489 s | 318 MB |
| compare_brain | 26 s | 68 s | 339 MB |
| compare_melanoma | 193 s | 67 s | 341 MB |

Their classification scores are meaningless for medicine and are not listed.

Also exercised: job array, merging and evaluation with a stand-in for `sbatch`;
external validation, including refusal of overlapping tables; downloads from a
local server that truncates files. Repeated runs, with one or two processes,
gave identical files.

## Independent audits

Three separate reviews (mathematics, experimental design, reproducibility) were
made by AI agents that had not written the code. They are not a substitute for
human peer review. Defects they found and that were fixed include: intervals that
were too narrow, external data accepted under changed ids or different settings,
networks holding out data that the original did not, crashes on thin masks,
truncated downloads, shards of different configurations being merged, and
results depending on row order. What could not be fixed is in
[LIMITATIONS.md](LIMITATIONS.md).
