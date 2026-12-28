# Datasets

No data are included. **None of these datasets was available in the development
environment**: the loaders were tested on small files built in the documented
formats, not on the real downloads. Each loader checks labels and counts and
warns about differences.

| Dataset | Role | Group available | Download |
|---|---|---|---|
| Figshare 1512427 (Cheng) | Data of the 2020 paper | Patient ID | Script |
| PH2 | Data of the 2023 paper | **None** | By hand, registration form |
| ISIC 2016, ISIC 2017 | External data for melanoma | **None** | Script |
| ISIC 2018 task 3 / HAM10000 | Larger external data | Lesion ID | By hand |

Licences below are as stated by the providers in December 2026. Check them
yourself before use.

## Figshare brain tumours

3064 T1-weighted contrast-enhanced slices of 233 patients. Labels: 1 meningioma
(708), 2 glioma (1426), 3 pituitary (930).

```bash
python scripts/download_figshare_brain.py data/brain                    # shows the licence
python scripts/download_figshare_brain.py data/brain --accept-license
```

With files you already have: `roi-complexity figshare FOLDER --out manifest.csv`.
Add `--subset 80` for the size of the 2020 study; which 80 images were used is
not known. The dataset's own patient-wise folds (`cvind.mat`) are copied to the
column `official_fold` when present.

Fit to the paper: meningioma stands for "benign", glioma for "malignant". The
files contain no tumour grade, so glioblastoma cannot be singled out. The task is
to tell two tumour types apart, not benign from malignant in general.

## PH2

200 dermoscopic images: 80 common nevi, 80 atypical nevi, 40 melanomas, with
expert masks. Fill in the form at <https://www.fc.up.pt/addi/ph2%20database.html>,
unpack the archive, then:

```bash
roi-complexity ph2 "data/PH2Dataset" --out data/ph2.csv
```

The label is melanoma against both kinds of nevi, as in the 2023 paper. PH2
publishes no patient IDs, so independence of the images cannot be checked and
splitting by patient is impossible. Reports say so.

## ISIC 2016 and 2017

```bash
python scripts/download_isic.py 2016 data/isic2016
python scripts/download_isic.py 2017 data/isic2017
```

| Year | Label rule |
|---|---|
| 2016 | "malignant" becomes melanoma. The benign class may contain non-melanocytic lesions |
| 2017 | `melanoma` = 1. Seborrheic keratoses are dropped, because PH2 has only melanocytic lesions |

Neither year has patient or lesion IDs. The ISIC sets **overlap with each other**:
do not use one as external test for another. PH2 is a separate collection.

## ISIC 2018 task 3 and HAM10000

```bash
# HAM10000: metadata contains the lesion ID
roi-complexity isic IMAGES HAM10000_metadata.csv --masks MASKS --melanocytic-only --out ham.csv
# ISIC 2018 task 3: lesion IDs are in a separate file
roi-complexity isic IMAGES ISIC2018_Task3_Training_GroundTruth.csv \
    --groupings ISIC2018_Task3_Training_LesionGroupings.csv --out isic2018.csv
```

HAM10000 metadata without a file extension must be renamed to `.csv`. Several
images can show one lesion; the lesion ID keeps them together. ISIC 2020 labels
are recognised too, with patient IDs, but there are no masks.

## Other data

Any CSV with the columns `image, label, mask, group` works; see `README.md`.
