# ChaosRadiomics

[![DOI: 10.5281/zenodo.25704609](https://zenodo.org/badge/DOI/10.5281/zenodo.25704609.svg)](https://doi.org/10.5281/zenodo.25704609)

The Python package and command-line interface retain the name `roi-complexity`.

Python tools for measuring boundary irregularity and texture in segmented 2D images.
Extract a feature table from image–mask pairs or compare classifiers with patient-grouped
splits when patient IDs are available.

Based on research in [brain MRI](https://doi.org/10.1016/j.bspc.2020.102025)
and [dermoscopy](https://doi.org/10.1016/j.bspc.2022.104300).
Some steps are reconstructed from published descriptions. The synthetic examples
demonstrate the software only.

**Reproducibility.** Sepehr Salem Ghahfarokhi reports reproducing the published results in his own runs. See the [experiment guide](REPRODUCIBILITY.md) for the distinction between historical protocols and patient-grouped evaluation. Scores from these protocols should be reported separately.

## Try two contours

From the repository root with Python 3.10+ and NumPy installed, run
`python examples/contours.py`. The example adds ripples to a smooth boundary
sampled at 256 angles. Higuchi measures the radius series and Katz measures the
planar contour. Compare your output with [expected.csv](examples/expected.csv).

## Extract features from one image

```bash
python -m pip install -e .
python examples/roi.py > features.csv
```

The [example](examples/roi.py) produces one row with 59 features. Replace
`image` and `mask` with equally sized 2D arrays. Use a Boolean mask with
True inside the region. Keep pixel spacing consistent across samples.

## Run the full synthetic demo

```bash
roi-complexity demo
```

The demo creates a small synthetic dataset, runs the basic pipeline on it and
writes `demo/results/report.md`. It takes a few minutes. The images are random
shapes; the scores only show that the software works.

## The three modes

```bash
roi-complexity experiment configs/brain_2020.yaml    data/brain/manifest.csv --out runs/brain
roi-complexity experiment configs/melanoma_2023.yaml data/ph2.csv            --out runs/melanoma
roi-complexity experiment configs/enhanced.yaml      manifest.csv            --out runs/enhanced
```

| Mode | Content |
|---|---|
| `brain_2020`, `melanoma_2023` | The published features, selection, classifiers and protocols, plus a leakage-safe evaluation of the same method. `variant: source` follows the MATLAB code, `variant: text` the paper |
| `enhanced` | Corrected and additional features, tuned models, ablation |
| `compare_brain`, `compare_melanoma` | Published against enhanced features on the same images and folds |

| Document | Content |
|---|---|
| [METHODOLOGY_AUDIT.md](METHODOLOGY_AUDIT.md) | Each published step, its implementation and status; inconsistencies in the papers |
| [VALIDATION_REPORT.md](VALIDATION_REPORT.md) | Numerical checks and their results |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Exact commands, SLURM, seeds |
| [DATASETS.md](DATASETS.md) | Downloads, labels, patient IDs |
| [LIMITATIONS.md](LIMITATIONS.md) | Open points |
| [CHANGELOG.md](CHANGELOG.md) | Changes |

## Use your own data

Write a CSV with one row per image:

```csv
image,mask,label,group
images/001.png,masks/001.png,benign,patient01
images/002.png,masks/002.png,benign,patient01
images/003.png,masks/003.png,malignant,patient02
```

```bash
roi-complexity run manifest.csv --out results
```

| Column | Needed | Meaning |
|---|---|---|
| `image` | yes | PNG, JPEG, TIFF, NumPy `.npy` or DICOM (`pip install -e ".[dicom]"`). Colour becomes grey. |
| `label` | yes | Class name. Two or more classes. |
| `mask` | see below | Same size as the image; bright pixels are the region. |
| `group` | **strongly advised** | Patient, lesion or slide. All its images stay on one side of every split. |
| `id` | no | Unique name for the row. |

Paths are relative to the CSV. Without `group`, every image counts as
independent and the report warns you.

**No masks?** `roi-complexity segment manifest.csv` writes masks with the
paper's fuzzy C-means method. It takes the brightest region, which suits
contrast-enhanced tumours and little else. Look at the masks before using them.

**Public datasets:** loaders and download scripts for the figshare brain
tumours, PH2 and ISIC are described in [DATASETS.md](DATASETS.md).

## What you get

| File | Content |
|---|---|
| `report.md`, `balanced_accuracy.png` | Summary to read first |
| `features.csv` | One row per image, columns named `family.feature` |
| `metrics.csv` | Every feature set with every model, with 95% intervals |
| `metrics_image_level_split.csv` | The same with leakage allowed, to show the size of the effect |
| `predictions.csv` | Every held-out prediction |
| `univariate.csv` | AUC of each feature alone (two classes) |
| `errors.csv` | Images that could not be processed, if any |
| `run.json` | Versions, settings, seed and file hashes |

`extract` and `evaluate` run the two halves separately. From Python:

```python
from roi_complexity import extract_features

features = extract_features(image, mask)  # two 2-D arrays -> dict
```

## Features

| Family | Features | In the paper | In the MATLAB code |
|---|---|---|---|
| `contour` | box-counting, Katz, Higuchi and Petrosian dimension; approximate, sample and permutation entropy; largest Lyapunov exponent; Lyapunov spectrum (max, mean); K-S entropy | FD, ApEn, LLE, mean LE | Lyapunov only |
| `interior` | the same series measures on pixel values, differential box counting, 2-D sample entropy | no | 1-D measures |
| `texture` | GLCM contrast, correlation, energy, homogeneity and entropy of the LH and HL wavelet bands at 5 levels | yes | on PCA loadings |
| `intensity` | mean, SD, RMS, variance, smoothness, skewness, kurtosis, entropy | no | on PCA loadings |
| `shape` | area, perimeter, compactness, solidity, eccentricity, extent, radial variation | no | no |
| `legacy` | the 24 features of the MATLAB code | | yes |

`shape` is the baseline. If complexity features do not beat compactness and
solidity on your data, the simple ones are the better choice.

A value that cannot be computed, such as a deep wavelet level on a small region,
is left empty and filled with the training-fold median.

## Differences from the MATLAB code

The original functions are kept as the `legacy` family. The default features
change the following:

| Original behaviour | Now |
|---|---|
| Box counting casts the normalised signal to logical, so the result depends almost only on the number of pixels | Box counting of the contour itself |
| Pixel values are read column by column, so rotating the image changes the features | Averaged over all flips and rotations, plus true 2-D measures |
| Lyapunov: no phase-space embedding, no exclusion of neighbours in time, the four largest local values are kept | Delay embedding, exclusion window, Rosenstein exponent and Jacobian spectrum |
| Pixel noise on a smooth contour looks chaotic | Sub-pixel contour; discs are reported as regular |
| GLCM is computed on PCA loadings of the level-3 wavelet coefficients | GLCM of the LH and HL bands at 5 levels, as in the paper |
| Black background inside the box adds mask shape to the texture | Background is excluded |
| One random split by image | Repeated cross-validation by group |
| `feedforwardnet`, `patternnet`, `fitnet` | One network with the same layers (15, 19) |

Classifiers are scikit-learn versions, so scores will not equal MATLAB's.

## Checks

```bash
pip install -e ".[dev]"
pytest                      # about 5 minutes on 2 cores
python tools/validate.py    # the numbers in VALIDATION_REPORT.md
```

## Limits

- A positive Lyapunov exponent of a contour is an irregularity score. It does not
  show that a tumour is a chaotic system. On 256 points even a smooth periodic
  curve can reach about 0.1.
- Contour features inherit every flaw of the mask. Compare masks made the same
  way for all classes.
- Differential box counting underestimates rough surfaces. Use it to compare.
- The report tries many combinations. Its best row is optimistic; choose the
  model beforehand or confirm it on new data.
- 2-D images only. Research software, not for clinical use.

## Citation and licence

ChaosRadiomics is available under the [MIT License](LICENSE). Please cite the software and relevant papers listed in [CITATION.cff](CITATION.cff).

## Share research use

If you used the software, open a Research use issue with the version, features
and an optional public link. Omit patient data and confidential material.
