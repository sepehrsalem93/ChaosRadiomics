import warnings

import h5py
import numpy as np
import pandas as pd
import pytest
from skimage.io import imsave

from roi_complexity import data, datasets


def figshare(folder, items, cvind=None):
    img, mask = data.synthetic_sample(0.05, 0.7, np.random.default_rng(0), size=96)
    for i, (lab, pid) in enumerate(items, 1):
        with h5py.File(folder / f"{i}.mat", "w") as f:
            g = f.create_group("cjdata")
            g["image"], g["tumorMask"] = img.T.astype("i2"), mask.T.astype("u1")
            g["label"] = np.array([[float(lab)]])
            g["PID"] = np.array([[ord(c)] for c in pid], "u2")
    if cvind is not None:
        with h5py.File(folder / "cvind.mat", "w") as f:
            f["cvind"] = np.array([cvind], float).T


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_figshare_labels_patients_folds_and_subset(tmp_path):
    items = [(1, "100"), (1, "100"), (2, "MR7"), (2, "MR8"), (3, "9"), (1, "101"), (2, "MR8")]
    figshare(tmp_path, items, cvind=[1, 1, 2, 3, 4, 5, 3])
    df = datasets.figshare_brain(tmp_path, tmp_path / "m.csv")
    assert list(df["label"]) == ["meningioma"] * 2 + ["glioma"] * 2 + ["meningioma", "glioma"]
    assert list(df["group"]) == ["100", "100", "MR7", "MR8", "101", "MR8"]
    assert list(df["official_fold"]) == [1, 1, 2, 3, 5, 3]
    sub = datasets.figshare_brain(tmp_path, tmp_path / "s.csv", subset=4)
    assert sub["label"].value_counts().to_dict() == {"meningioma": 2, "glioma": 2}
    with pytest.raises(ValueError, match="multiple"):
        datasets.figshare_brain(tmp_path, tmp_path / "s.csv", subset=3)


def test_incomplete_figshare_download_is_flagged(tmp_path):
    figshare(tmp_path, [(1, "1"), (2, "2")])
    with pytest.warns(UserWarning, match="incomplete"):
        datasets.figshare_brain(tmp_path, tmp_path / "m.csv")


def make_ph2(root, rows, sep="||"):
    names = [r[0] for r in rows]
    for n in names:
        base = root / "PH2 Dataset images" / n
        for d, f, v in (
            ("Dermoscopic_Image", n, 100),
            ("lesion", f"{n}_lesion", 255),
            ("roi", f"{n}_R1", 255),
        ):
            (base / f"{n}_{d}").mkdir(parents=True, exist_ok=True)
            a = np.zeros((20, 30), np.uint8)
            a[5:15, 5:20] = v
            imsave(base / f"{n}_{d}" / f"{f}.bmp", a, check_contrast=False)
    head = "||   Name || Histological Diagnosis || Clinical Diagnosis || Asymmetry ||"
    body = [f"|| {n} ||    || {c} || 0 ||" for n, c in rows]
    (root / "PH2_dataset.txt").write_text("\n".join([head, *body, "", "Legends:", "0 - Common"]))


def test_ph2(tmp_path):
    make_ph2(tmp_path, [("IMD003", 0), ("IMD009", 1), ("IMD058", 2)])
    df = datasets.ph2(tmp_path, tmp_path / "p.csv")
    assert list(df["label"]) == ["non_melanoma", "non_melanoma", "melanoma"]
    assert list(df["diagnosis"]) == ["common_nevus", "atypical_nevus", "melanoma"]
    assert df["mask"][0].endswith("IMD003_lesion.bmp") and df["image"][0].endswith("IMD003.bmp")
    m = data.load_manifest(tmp_path / "p.csv")
    assert data.read_mask(m["mask"][0]).sum() == 150


def test_ph2_unexpected_code(tmp_path):
    make_ph2(tmp_path, [("IMD003", 7)])
    with pytest.raises(ValueError, match="unexpected diagnosis"):
        datasets.ph2(tmp_path, tmp_path / "p.csv")


def write_images(folder, ids):
    folder.mkdir()
    for i in ids:
        imsave(folder / f"{i}.jpg", np.zeros((8, 8, 3), np.uint8), check_contrast=False)
    return folder


ISIC_CSV = {
    "2016 train": ("ISIC_0,malignant\nISIC_1,benign\nISIC_2,benign\n", [1, 0, 0]),
    "2016 test": ("ISIC_0,0.0\nISIC_1,1.0\nISIC_2,0.0\n", [0, 1, 0]),
    "2017": (
        "image_id,melanoma,seborrheic_keratosis\nISIC_0,1.0,0.0\nISIC_1,0.0,1.0\nISIC_2,0.0,0.0\n",
        [1, 0, 0],
    ),
    "2018": (
        "image,MEL,NV,BCC\nISIC_0,0,1,0\nISIC_1,1,0,0\nISIC_2,0,0,1\n",
        [0, 1, 0],
    ),
    "HAM10000": (
        "lesion_id,image_id,dx\nHAM_1,ISIC_0,mel\nHAM_1,ISIC_1,mel\nHAM_2,ISIC_2,nv\n",
        [1, 1, 0],
    ),
    "2020": (
        "image_name,patient_id,target\nISIC_0,IP_1,0\nISIC_1,IP_1,1\nISIC_2,IP_2,0\n",
        [0, 1, 0],
    ),
}


@pytest.mark.parametrize("kind", ISIC_CSV)
def test_isic_label_formats(tmp_path, kind):
    text, want = ISIC_CSV[kind]
    (tmp_path / "l.csv").write_text(text)
    img = write_images(tmp_path / "i", ["ISIC_0", "ISIC_1", "ISIC_2"])
    df = datasets.isic(img, tmp_path / "l.csv", tmp_path / "m.csv")
    assert [int(v == "melanoma") for v in df["label"]] == want
    assert df["group"].nunique() == (2 if kind in ("HAM10000", "2020") else 3)


def test_isic_groupings_masks_and_melanocytic_only(tmp_path):
    (tmp_path / "l.csv").write_text(ISIC_CSV["2018"][0])
    (tmp_path / "g.csv").write_text("image,lesion_id\nISIC_0,A\nISIC_1,B\nISIC_2,A\n")
    img = write_images(tmp_path / "i", ["ISIC_0", "ISIC_1", "ISIC_2"])
    masks = write_images(tmp_path / "s", ["ISIC_0_segmentation", "ISIC_1_segmentation"])
    kw = dict(groupings=tmp_path / "g.csv", masks=masks, melanocytic_only=True)
    df = datasets.isic(img, tmp_path / "l.csv", tmp_path / "m.csv", **kw)
    assert list(df["id"]) == ["ISIC_0", "ISIC_1"] and list(df["group"]) == ["A", "B"]


def test_isic_unknown_label_is_an_error(tmp_path):
    (tmp_path / "l.csv").write_text("ISIC_0,maybe\n")
    with pytest.raises(ValueError, match="unexpected label"):
        datasets.isic(tmp_path, tmp_path / "l.csv", tmp_path / "m.csv")
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "u.csv")
    with pytest.raises(ValueError, match="unrecognised"):
        datasets.isic(tmp_path, tmp_path / "u.csv", tmp_path / "m.csv")
