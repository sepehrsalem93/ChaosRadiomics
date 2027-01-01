# Methodology audit

Comparison of the implementation with

- **[B]** Brain tumour paper, Biomed. Signal Process. Control 61 (2020) 102025,
- **[M]** Melanoma paper, Biomed. Signal Process. Control 80 (2023) 104300,
- **[C]** the 15 supplied MATLAB files of the brain study.

No MATLAB code of the melanoma study was available. MATLAB itself was not
available either; "Octave" means that the supplied `.m` files were run in GNU
Octave.

## Status labels

| Label | Meaning |
|---|---|
| **Verified** | Agrees numerically with the original code (Octave) or with an analytical result |
| **As described** | Follows the paper's text; no reference output exists to compare with |
| **Approximation** | A known difference from the original, stated in the table |
| **Assumption** | The papers and code do not say; a choice had to be made |
| **New** | Not in either paper |

## Summary

1. **Audit scope.** Real images were unavailable in the development environment.
   This audit covers implementation and protocol differences. The
   [author report and study protocols](REPRODUCIBILITY.md#reproduction-record) are documented separately.
2. **Text and code of [B] describe different methods.** Each published mode
   therefore has a `source` and a `text` variant.
3. The 24 features of `Main_Code.m` are **verified**, including the wavelet and
   PCA steps that were open before.
4. For [M], the data set is **PH2, not ISIC**. ISIC is only usable as external data.
5. Several published numbers contradict the papers' own formulas (last section).
   These need checking against the original records.

## Correspondence table: brain_2020

| Step | Paper | MATLAB code | Python | Status |
|---|---|---|---|---|
| Data | Figshare, 80 meningioma/glioma images | Two folders chosen by hand | `datasets.figshare_brain`, `--subset 80` | Assumption: which 80 images is unknown |
| Classes | Benign / malignant | Labels 1 / 2 | meningioma / glioma | As described. The data have no grade; "GBM" cannot be confirmed |
| Segmentation | Fuzzy C-means, 4 groups | None: uses the dataset's `tumorMask` | `mask` or `segment.segment_brain` | Text variant: threshold as described, tumour selection is an assumption |
| FCM details | Eqs. 1-2 are hard C-means | Fig. 3 caption "Fcm1, level = 0.354902" | `segment.fcm_threshold`: 3 classes | The caption has the form of File Exchange 8351 (`fcmthresh`), which uses 3 classes |
| Boundary | `bwboundaries` | same | `legacy.trace_boundary` | Verified: identical on 300 random masks |
| Time series | Eq. 14, distance to centre of mass | same | `published.boundary_series` | Verified |
| Wavelet | db4, 5 levels, LH and HL | db4, **3 levels**, all bands side by side | `legacy.dwt_features` / `published.text_texture` | Source: verified. Text: as described |
| PCA | not mentioned | `pca` of the level-3 coefficients; statistics of the **loadings** | `legacy.pca_coeff` | Verified |
| GLCM | d = 1, four angles, eqs. 7-11 | MATLAB defaults: one angle, 8 levels, range [0, 1] | `legacy._graycomatrix` / `texture.glcm` | Source: verified. Text: 8 levels, range per band, averaging are assumptions |
| GLCM entropy | Eq. 11, from the GLCM | `entropy(G)`: histogram of the loadings | both variants | Source: verified |
| Further statistics | not mentioned | mean, SD, RMS, variance, smoothness, kurtosis, skewness, IDM | `legacy.loading_statistics` | Verified |
| Fractal dimension | Box counting of the boundary, eqs. 12-13 | Box counting of the pixel **series**, plus Higuchi, Katz, Petrosian | `published.boundary_box_counting` / `legacy.box_counting` | Source: verified. Text: box sizes are an assumption; reads low on small objects |
| Lyapunov exponent | Delay embedding and Jacobians, eqs. 15-21 | Nearest-neighbour divergence of the scalar series, **no embedding**; four largest local values | `chaos.lyapunov_spectrum` / `legacy.lyapunov` | Source: verified. Text: correct on known systems when m and tau are given |
| m, tau | "need to be calculated" | not used | mutual information, false neighbours | Assumption. The automatic choice fails on discrete maps |
| ApEn | Eqs. 22-26 on the time series | on the **interior pixels**, m = 1, r = 0.2 SD | both variants | Source: verified. m and r in the text variant are taken from the code |
| SVM | RBF | `fitcsvm`, RBF, standardised, automatic scale | `networks.MatlabSVM` | Approximation: MATLAB's scale heuristic is undocumented; median distance used |
| KNN | k not given | k = 5, standardised | `networks.MatlabKNN` | As in the code |
| Pattern net | "deep network" | [15 19], `trainlm`, MSE, 200 epochs | `networks.LMNetwork` | Approximation, see below |
| Evaluation | Random 80/20, "several" runs | One random 80/20 split | `historical.repeated_holdout` | 10 runs assumed |
| Extra classifiers | not mentioned | naive Bayes, ensemble, feedforwardnet, fitnet | available in `run` / as models | Not part of the published mode |

## Correspondence table: melanoma_2023

| Step | Paper | Python | Status |
|---|---|---|---|
| Data | PH2: 40 melanoma, 160 other | `datasets.ph2` | As described |
| Rescaling | 766 x 576 | `published.resize_melanoma` | As described. PH2 images are 768 x 560, so this slightly changes the aspect ratio |
| Grey conversion | "changed into binary" | `rgb2gray` weights | Assumption |
| Segmentation | ORACM (Talu 2013) | `segment.oracm`, `segment.segment_lesion` | **Interpretation**, see below |
| Nonlinear indices | BCM, HFD, KFD, PFD, LLE, ApEn, PermEn, SampEn | `published.melanoma_2023` | `text`: as described. `source`: verified functions, but their use in [M] is inferred |
| Permutation entropy | Order not given | order 3 (`text`), 2 (`source`) | Order 2 cannot exceed ln 2 = 0.693, but Table 1 reports 0.924 |
| Texture | Table 2, 13 features | `legacy.dwt_features` (`source`) | Inferred: the table lists exactly the outputs of `DWT_featurs.m` |
| Diameter | Largest boundary distance | `published.feret_diameter` | As described; pixels, not mm |
| NSGA-II | Table 3 | `selection.nsga2` | Table 3 values used. The mutation percentage is missing there; 0.4 assumed |
| GA, PSO, WWO | Table 3 | `selection.ga`, `.pso`, `.wwo` | Table 3 values used. WWO population and iterations missing; those of GA/PSO used |
| Objective | "objective function", values 0.0012-0.0198 | `selection.NetworkError` | **Assumption**: weighted MSE of a small network |
| Number of features | 8 | front member with at most 8 | As described |
| Order of steps | Selection "offline", before classification | `historical.selection_then_kfold` | As described. This leaks test data |
| Cross-validation | 5-fold | stratified, by image | Stratification assumed |
| Classifiers | SVM, KNN, Pat net, FF net, Fit net (Table 5) | `networks.*` | As for [B] |

## Points that needed interpretation

**ORACM.** Secondary sources give the update as d(phi)/dt = H(spf(I)) phi. Read
literally with H between 0 and 1, phi never changes sign and the contour cannot
move. The implementation uses the block-thresholding reading: phi is set from
the sign of the pressure force, then regularised by morphological opening and
closing. The structuring element (disc, radius 3), the start box, the stopping
rule, inverting the image and choosing the central region are assumptions. The
original paper is closed access and its code was not available. Compare with
Talu's code (File Exchange 49034) before claiming ORACM results.

**Networks and the validation split.** `NN_Run.m` asks for a 70/15/15 split but
sets `divideMode = 'time'`. For a plain matrix there is one time step, so no
sample is held out. Fig. 10 of [M] fits this: it shows only a training curve and
an error of 4.8e-32, which is memorisation of the training data. The published
modes therefore train without validation; `patternnet+validation` and so on give
the other reading. One MATLAB run settles it: `[net, tr] = train(...); tr.valInd`.

**Networks, other differences.** Implemented from the published algorithm:
Nguyen-Widrow initialisation, tansig hidden layers, the damping schedule of
`trainlm`. Assumed: a logistic output for `patternnet` with a single target row,
because a softmax over one unit is constant. MATLAB's random numbers are not
reproducible here. Outputs outside the label range go to the nearest class;
MATLAB's `round` could create a third class.

**FF net and Fit net are the same model.** `NN_Run.m` gives both the same layers,
training function and settings; `fitnet` differs from `feedforwardnet` only in its
plots. With the same seed they give identical results here. The published gap
(90.84% against 93.89% accuracy, [M] Table 6) therefore reflects the random start,
and shows how much a single run can vary.

**Unusual masks.** `Main_Code.m` stops with an error for regions at the top or
left border or with 128 pixels or fewer, mixes the properties of several regions,
and appends hole boundaries to the series. The port uses the largest region and
its outer boundary and returns a value.

## What the enhanced mode changes (New)

| Problem in the original code | Enhanced mode |
|---|---|
| Box counting converts the z-scored signal to logical; the result depends on the series length only | Box counting of the contour on a fixed grid |
| Pixels are read column by column; a 90° rotation changes features by up to 1.6 SD | Averages over all flips and rotations, 2-D sample entropy |
| RMS of PCA loadings is 1/sqrt(number of columns): it encodes the width of the region | GLCM of wavelet bands inside the mask |
| Black background inside the box enters the texture | Background excluded |
| Lyapunov value without embedding; pixel noise on a disc looks chaotic | Sub-pixel contour, embedding, exclusion window, disc rule |
| Split by image | Split by patient, nested selection and tuning |

Also new: K-S entropy, differential box counting, shape baselines, ablation,
paired comparison, external validation.

## Inconsistencies in the published numbers

Found by comparing the tables with the papers' own definitions and with the
supplied code. They may be transcription errors or undocumented steps. They
should be checked against the original records before the papers are used as a
reference.

1. **Accuracy outside sensitivity and specificity.** For one test set, accuracy
   always lies between the two. It does not in all 6 columns of [B] Tables 5-6,
   nor in 13 of the 15 columns of [M] Tables 6-8. Averaging over runs can loosen
   this only slightly. Example, [M] Pat net: 100% sensitivity and 100% specificity
   require 100% accuracy; 99.24% is reported.
2. **Different values for the same result in [M].** Pat net accuracy is 92.24% in
   the abstract, 99.24% in Table 6 and 99.95 in Fig. 9. SVM is 95.55% in Table 6
   and 93.55 in Fig. 9. Fig. 11 places Pat net at a false-positive rate near 4.6%,
   while Table 6 gives 100% specificity.
3. **Identical values in both papers' texture tables**, although organ, data set
   and image type differ. Correlation, malignant and melanoma: 0.119 ± 0.043 in
   both. Identical standard deviations: correlation 0.047, energy 0.070 and 0.063,
   homogeneity 0.025.
4. **Values above their mathematical maximum.**
   - Box counting: [M] reports 2.19 and 3.67; a planar curve cannot exceed 2. The
     supplied function cannot exceed 1, so it did not produce the 1.03 and 1.27 of
     [B] either.
   - Petrosian: [M] reports 1.88; the supplied function cannot exceed 1.161.
   - Higuchi: [M] reports 3.67; the theoretical range is 1 to 2, although
     estimates can exceed 2 on finite data.
5. **Texture values that exclude each other.** Homogeneity must be at least
   1 - contrast/2. [B] malignant: contrast 0.411 requires 0.795, reported 0.577.
   [M] melanoma: contrast 0.515 requires 0.743, reported 0.595.
6. **GLCM entropy too large for the energy.** [B] benign: energy 0.757 allows at
   most 3.9 bits even with 256 grey levels; 4.04 is reported. The supplied code
   computes a different entropy, which explains this.
7. **Region size in [M].** With the supplied code, RMS = 1/sqrt(columns). The
   reported 0.133 corresponds to a region about 63-70 pixels wide and 0.117 to
   about 95-102. That is small for lesions in 766 x 576 images, so the texture may
   have been computed at another resolution.
8. **Smaller points.** [B] complexity-only Pat net accuracy: 96.8% in Table 6,
   96.7% in Table 7. Texture lowers KNN accuracy from 88.7% to 82.8%, although the
   text calls the combination better. [B] eqs. 5 and 6 use the same filter. [M]
   eq. 4 misses a factor k in the second index.
