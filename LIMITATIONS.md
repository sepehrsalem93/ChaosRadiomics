# Remaining limitations and unresolved discrepancies

## Scope of the v0.2.0 development checks

1. These checks used synthetic images. They do not establish either study's
   accuracy on real data. See the [author report and study protocols](REPRODUCIBILITY.md#reproduction-record).
2. The loaders were tested on files built to match the documented formats, not on
   the real downloads.
3. FCM tumour selection and ORACM were tested on synthetic images only. Compare
   the Dice values in `segmentation_quality.csv` with the expert masks first.

## Needs MATLAB or the authors' records

4. `NN_Run.m`: did `divideMode = 'time'` hold out any samples? (`tr.valInd`)
5. MATLAB's automatic SVM kernel scale; replaced by the median distance.
6. The output function MATLAB uses for `patternnet` with one target row.
7. MATLAB's own `dwt2`, `pca`, `graycomatrix`, `graycoprops` and `entropy` were not
   run. The substitutes agree with stored MATLAB output (1-D wavelet transform)
   and with independent Octave code.
8. Which 80 brain images were used, and in how many runs.
9. The MATLAB code of the melanoma study. Without it, `melanoma_2023` with
   `variant: source` is an inference from Table 2.
10. ORACM: the update rule as coded by its author, its structuring element and
    start contour, and any clean-up afterwards.
11. The objective function of the feature selection, the NSGA-II mutation
    percentage, and WWO's population size and iterations.
12. m, tau, r and the entropy orders used for the published tables.
13. The inconsistencies listed at the end of METHODOLOGY_AUDIT.md.

## Method

14. A Lyapunov exponent of a contour is an irregularity score, not proof of chaos.
    With 256 points, smooth periodic curves reach about 0.1. In the `text`
    variants even discs give clearly positive values (0.4 to 0.9).
15. The automatic choice of m and tau fails on discrete maps such as the logistic
    map; it suits smoothly varying series only.
16. The `text` box counting of the boundary reads 0.82 to 0.95 for discs instead
    of 1, depending on their size.
17. Published features change by up to 1.6 SD when the image is rotated by 90°.
    All features depend on how the mask was drawn; see the stability table.
18. Differential box counting underestimates rough surfaces.
19. `shape.area` and the wavelet features depend on pixel size. The enhanced mode
    does not resample, so datasets of different resolution are not comparable
    without rescaling them first.

## Evaluation

20. PH2, ISIC 2016 and ISIC 2017 have no patient or lesion IDs. Splitting by
    patient is impossible there, and leakage cannot be excluded.
21. The 95% intervals are approximate: with 20 groups, or without any signal,
    they contained the true value in only 83 to 91% of simulations.
22. External validation finds shared ids, identical images and identical features.
    It cannot find rescaled copies or one patient under two names.
23. The historical protocols leak test data by design.
24. The published networks accept two classes only.
25. Results can change with other library versions, because scikit-learn may
    assign folds differently. Use `requirements-lock.txt` for exact repetition.

## Software

26. Run on Linux only. macOS was checked by reading the code; the CI file covers
    it but has never run. SLURM scripts were tested with a stand-in for `sbatch`.
27. The download scripts were tested against a local server, not the real hosts.
28. 2-D images only. Research software, not for clinical use.
29. External datasets retain their own licences. See [DATASETS.md](DATASETS.md).
