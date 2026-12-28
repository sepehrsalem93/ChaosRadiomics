"""Manifests for the public datasets, with label and count checks.

Nothing here downloads data; see ``scripts/download_*.py`` and DATASETS.md.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FIGSHARE_LABELS, read_figshare_mat

FIGSHARE_COUNTS = {"meningioma": 708, "glioma": 1426, "pituitary": 930}
PH2_COUNTS = {"common_nevus": 80, "atypical_nevus": 80, "melanoma": 40}
PH2_CLASSES = {"0": "common_nevus", "1": "atypical_nevus", "2": "melanoma"}
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _check_counts(found, expected, what):
    diff = {k: (found.get(k, 0), v) for k, v in expected.items() if found.get(k, 0) != v}
    if diff:
        text = ", ".join(f"{k}: {a} found, {b} expected" for k, (a, b) in diff.items())
        warnings.warn(f"{what} is incomplete or altered ({text})", stacklevel=3)


def _write(df, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def figshare_brain(folder, out, classes=("meningioma", "glioma"), subset=None, seed=0):
    """Figshare 1512427 (Cheng). Group = patient ID stored in every file.

    subset : total number of images, drawn evenly from the classes. The 2020
        paper used 80 images without saying which; a subset imitates the size,
        not the selection.
    """
    bad = set(classes) - set(FIGSHARE_LABELS.values())
    if bad:
        raise ValueError(f"unknown classes {sorted(bad)}")
    files = [f for f in Path(folder).rglob("*.mat") if f.name != "cvind.mat"]
    files.sort(key=lambda f: (not f.stem.isdigit(), int(f.stem) if f.stem.isdigit() else 0, f.stem))
    if not files:
        raise ValueError(f"no .mat files found in {folder}")
    rows, seen = [], {}
    for f in files:
        d = read_figshare_mat(f)
        if f.stem in seen:
            raise ValueError(f"duplicate image {f.stem}: {seen[f.stem]} and {f}")
        seen[f.stem] = f
        p = str(f.resolve())
        rows.append(dict(id=f.stem, image=p, mask=p, label=d["label"], group=d["patient"]))
    df = pd.DataFrame(rows)
    _check_counts(df["label"].value_counts().to_dict(), FIGSHARE_COUNTS, "the figshare dataset")
    if df.groupby("group")["label"].nunique().max() > 1:
        warnings.warn("some patients carry more than one tumour label", stacklevel=2)
    fold = _figshare_folds(folder, df)
    if fold is not None:
        df["official_fold"] = fold
    df = df[df["label"].isin(classes)]
    if df.empty:
        raise ValueError(f"no matching .mat files found in {folder}")
    if subset:
        per, rest = divmod(subset, len(classes))
        if rest:
            raise ValueError(f"subset must be a multiple of {len(classes)}")
        df = pd.concat(
            g.sample(per, random_state=seed) for _, g in df.groupby("label")
        ).sort_index()
    return _write(df, out)


def _figshare_folds(folder, df):
    """The dataset's own patient-wise 5-fold index (cvind.mat), if present."""
    import h5py

    hit = sorted(Path(folder).rglob("cvind.mat"))
    if not hit:
        return None
    try:
        with h5py.File(hit[0], "r") as f:
            ind = np.array(f["cvind"]).ravel().astype(int)
    except OSError:  # saved in the older MAT format
        from scipy.io import loadmat

        ind = loadmat(hit[0])["cvind"].ravel().astype(int)
    if not df["id"].str.isdigit().all() or df["id"].astype(int).max() > len(ind):
        return None
    return ind[df["id"].astype(int) - 1]


def _find(root, stems, suffixes=("",)):
    """Index files below root by stem, keeping only wanted stems."""
    wanted = {s + x: s for s in stems for x in suffixes}
    out = {}
    for f in sorted(Path(root).rglob("*")):
        if f.suffix.lower() in IMAGE_EXT and f.stem in wanted:
            if wanted[f.stem] in out:
                raise ValueError(f"two files for {f.stem}: {out[wanted[f.stem]]} and {f}")
            out[wanted[f.stem]] = f
    return out


def ph2(folder, out, binary=True):
    """PH2 (200 images), the dataset of the 2023 paper.

    Labels come from the "Clinical Diagnosis" column of PH2_dataset.txt.
    Non-melanoma = common + atypical nevi. PH2 publishes no patient IDs, so
    ``group`` is the image and independence of images cannot be verified.
    """
    root = Path(folder)
    table = next(iter(sorted(root.rglob("PH2_dataset.txt"))), None)
    if table is None:
        raise ValueError(f"PH2_dataset.txt not found below {folder}")
    header, rows = None, []
    for line in table.read_text(encoding="latin-1").splitlines():
        cells = [c.strip() for c in re.split(r"\|\|", line)]
        if header is None:
            if "Name" in cells and any(c.lower() == "clinical diagnosis" for c in cells):
                header = [c.lower() for c in cells]
            continue
        if len(cells) > 1 and re.fullmatch(r"IMD\d+", cells[header.index("name")]):
            rows.append((cells[header.index("name")], cells[header.index("clinical diagnosis")]))
    if not rows:
        raise ValueError(f"could not read any diagnosis from {table}")
    df = pd.DataFrame(rows, columns=["id", "code"])
    if not df["code"].isin(PH2_CLASSES).all():
        raise ValueError(
            f"unexpected diagnosis codes: {sorted(set(df['code']) - set(PH2_CLASSES))}"
        )
    df["diagnosis"] = df["code"].map(PH2_CLASSES)
    _check_counts(df["diagnosis"].value_counts().to_dict(), PH2_COUNTS, "PH2")
    images, masks = _find(root, df["id"]), _find(root, df["id"], ("_lesion",))
    missing = [i for i in df["id"] if i not in images or i not in masks]
    if missing:
        raise ValueError(f"{len(missing)} images or masks are missing, e.g. {missing[0]}")
    df["image"] = [str(images[i].resolve()) for i in df["id"]]
    df["mask"] = [str(masks[i].resolve()) for i in df["id"]]
    melanoma = df["diagnosis"] == "melanoma"
    df["label"] = np.where(melanoma, "melanoma", "non_melanoma") if binary else df["diagnosis"]
    df["group"] = df["id"]
    return _write(df[["id", "image", "mask", "label", "group", "diagnosis"]], out)


def _isic_labels(csv):
    """(id, diagnosis, patient or lesion) from any of the ISIC label formats."""
    first = Path(csv).open(encoding="utf-8-sig").readline().strip()
    if first.startswith("ISIC_"):  # 2016: no header
        t = pd.read_csv(csv, header=None, names=["id", "v"], dtype=str)
        v = t["v"].str.strip().str.lower()
        known = {"malignant", "1", "1.0", "benign", "0", "0.0"}
        if not v.isin(known).all():
            raise ValueError(f"unexpected label values in {csv}: {sorted(set(v) - known)}")
        return pd.DataFrame(
            {"id": t["id"], "melanoma": v.isin(["malignant", "1", "1.0"]), "group": None}
        )
    t = pd.read_csv(csv)
    cols = set(t.columns)
    if {"image_id", "melanoma", "seborrheic_keratosis"} <= cols:  # 2017
        return pd.DataFrame(
            {
                "id": t["image_id"],
                "melanoma": t["melanoma"].astype(float) > 0.5,
                "other": t["seborrheic_keratosis"].astype(float) > 0.5,
                "group": None,
            }
        )
    if {"image_id", "dx", "lesion_id"} <= cols:  # HAM10000 metadata
        return pd.DataFrame(
            {
                "id": t["image_id"],
                "melanoma": t["dx"] == "mel",
                "other": ~t["dx"].isin(["mel", "nv"]),
                "group": t["lesion_id"],
            }
        )
    if {"image", "MEL", "NV"} <= cols:  # 2018 task 3 / 2019
        return pd.DataFrame(
            {
                "id": t["image"],
                "melanoma": t["MEL"] > 0.5,
                "other": (t["MEL"] <= 0.5) & (t["NV"] <= 0.5),
                "group": None,
            }
        )
    if {"image_name", "patient_id", "target"} <= cols:  # 2020
        return pd.DataFrame(
            {"id": t["image_name"], "melanoma": t["target"] == 1, "group": t["patient_id"]}
        )
    raise ValueError(f"unrecognised ISIC label file {csv}: columns {sorted(cols)}")


def isic(images, labels, out, masks=None, groupings=None, melanocytic_only=False):
    """ISIC challenge or HAM10000 data as melanoma against the rest.

    groupings : CSV with columns image and lesion_id (ISIC 2018 task 3).
    melanocytic_only : drop non-melanocytic diagnoses, which PH2 does not
        contain. Possible only where the label file identifies them.
    """
    df = _isic_labels(labels)
    if groupings:
        g = pd.read_csv(groupings)
        col = "image" if "image" in g else "image_id"
        df["group"] = df["id"].map(g.set_index(col)["lesion_id"])
    if df["group"].isna().any():
        warnings.warn(
            "no patient or lesion ID for some images; each of these counts as its own "
            "group, so leakage between related images cannot be excluded",
            stacklevel=2,
        )
        df["group"] = df["group"].astype(object).where(df["group"].notna(), df["id"])
    if melanocytic_only:
        if "other" not in df:
            raise ValueError("this label file does not identify non-melanocytic lesions")
        df = df[~df["other"]]
    files = _find(images, df["id"])
    df = df.assign(image=df["id"].map(lambda i: str(files[i].resolve()) if i in files else None))
    if masks:
        found = _find(masks, df["id"], ("_segmentation", "_Segmentation"))
        df["mask"] = df["id"].map(lambda i: str(found[i].resolve()) if i in found else None)
    need = ["image"] + (["mask"] if masks else [])
    dropped = int(df[need].isna().any(axis=1).sum())
    if dropped:
        warnings.warn(f"{dropped} labelled images have no image or mask file", stacklevel=2)
    df = df.dropna(subset=need)
    if df.empty:
        raise ValueError("no image matched the label file")
    if df.groupby("group")["melanoma"].nunique().max() > 1 and "patient" not in str(labels):
        n = int((df.groupby("group")["melanoma"].nunique() > 1).sum())
        warnings.warn(f"{n} groups contain both classes (expected for patients)", stacklevel=2)
    df["label"] = np.where(df["melanoma"], "melanoma", "non_melanoma")
    return _write(df[["id", *need, "label", "group"]].sort_values("id"), out)
