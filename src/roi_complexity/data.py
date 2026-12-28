"""Reading manifests, images and masks, and generating the synthetic demo set."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

FIGSHARE_LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def read_figshare_mat(path):
    """One file of the Cheng brain-tumour dataset (MATLAB v7.3 / HDF5)."""
    import h5py

    with h5py.File(path, "r") as f:
        d = f["cjdata"]
        return {
            "image": np.array(d["image"]).T.astype(float),
            "mask": np.array(d["tumorMask"]).T > 0,
            "label": FIGSHARE_LABELS[int(np.array(d["label"]).ravel()[0])],
            "patient": "".join(chr(int(c)) for c in np.array(d["PID"]).ravel()),
        }


def _read_array(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.load(path, allow_pickle=False)
    if ext == ".dcm":
        try:
            import pydicom
        except ImportError as e:
            raise ImportError("reading DICOM needs: pip install pydicom") from e
        return pydicom.dcmread(path).pixel_array
    from skimage.io import imread

    return imread(path)


def read_image(path):
    """Load a 2-D grey-level image; colour is converted to luminance."""
    if Path(path).suffix.lower() == ".mat":
        return read_figshare_mat(path)["image"]
    a = _read_array(path).astype(float)
    if a.ndim == 3 and a.shape[2] in (3, 4):
        a = a[..., :3] @ [0.2125, 0.7154, 0.0721]
    a = np.squeeze(a)
    if a.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D image, got shape {a.shape}")
    return a


def read_mask(path):
    """Load a mask; anything above half its maximum counts as inside."""
    if Path(path).suffix.lower() == ".mat":
        return read_figshare_mat(path)["mask"]
    m = read_image(path)
    if m.max() <= 0:
        raise ValueError(f"{path}: mask is empty")
    return m > m.max() / 2


def load_manifest(path):
    """Read the CSV describing a dataset.

    Columns: image, label, and optionally mask, group, id. Paths are relative
    to the CSV file. ``group`` is the patient or other unit that must never be
    split between training and test data.
    """
    path = Path(path)
    df = pd.read_csv(path, dtype=str)
    missing = {"image", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")
    for col in ("image", "label", "group", "mask", "id"):
        if col in df and df[col].isna().any():
            raise ValueError(f"manifest has empty values in column '{col}'")
    for col in {"label", "group", "id"} & set(df.columns):
        df[col] = df[col].str.strip()
    if "id" not in df:
        df["id"] = [f"{i:05d}_{Path(p).stem}" for i, p in enumerate(df["image"])]
    if df["id"].duplicated().any():
        raise ValueError("manifest ids are not unique")
    for col in ("image", "mask"):
        if col in df:
            df[col] = [str((path.parent / p).resolve()) for p in df[col]]
    return df


def figshare_manifest(folder, out, classes=("meningioma", "glioma")):
    """Index a folder of figshare .mat files, using the patient ID as group."""
    rows = []
    out = Path(out)
    files = sorted(Path(folder).rglob("*.mat"))
    for f in files:
        if f.name == "cvind.mat":
            continue
        d = read_figshare_mat(f)
        if d["label"] in classes:
            p = str(f.resolve())
            rows.append(dict(id=f.stem, image=p, mask=p, label=d["label"], group=d["patient"]))
    if not rows:
        raise ValueError(f"no matching .mat files found in {folder}")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


def synthetic_sample(irregularity, roughness, rng, base=None, size=160):
    """Blob with a controllable boundary and texture on a noisy background."""
    yy, xx = np.mgrid[:size, :size] - size / 2
    theta = np.arctan2(yy, xx)
    base = rng if base is None else base
    phases = base.uniform(0, 2 * np.pi, 18)
    radius = base.uniform(24, 40)
    r = 1 + 0.12 * np.cos(2 * theta + phases[0])
    for k in range(3, 18):
        r += irregularity / np.sqrt(k) * np.cos(k * theta + phases[k] + rng.normal(0, 0.25))
    mask = np.hypot(yy, xx) < radius * rng.uniform(0.85, 1.15) * r
    tex = gaussian_filter(rng.normal(size=(size, size)), 1 / roughness)
    tex /= tex.std()
    img = 300 + 25 * gaussian_filter(rng.normal(size=(size, size)), 3) * 5
    img = np.where(mask, 700 + 60 * tex, img) + rng.normal(0, 12, (size, size))
    return np.clip(img, 0, 2000).astype(np.uint16), mask


def make_demo(out, patients=40, slices=3, seed=0, skin=False):
    """Write a synthetic two-class dataset and return its manifest path.

    skin : dark regions on a bright RGB background instead of bright ones.

    The images are random shapes. They exist to test the software and say
    nothing about real tumours.
    """
    from skimage.io import imsave

    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    rows = []
    for p in range(patients):
        cls = ("regular", "irregular")[p % 2]
        rng = np.random.default_rng([seed, p])
        irr = max(rng.normal(0.035 if cls == "regular" else 0.06, 0.012), 0.005)
        rough = max(rng.normal(0.6 if cls == "regular" else 0.75, 0.12), 0.3)
        for s in range(slices):
            base = np.random.default_rng([seed, p, 99])
            img, mask = synthetic_sample(irr, rough, rng, base)
            if skin:
                gray = np.clip(230 - img / 6.0, 0, 255)
                img = (gray[..., None] * [1.0, 0.85, 0.75]).astype(np.uint8)
            name = f"p{p:03d}_s{s}.png"
            imsave(out / "images" / name, img, check_contrast=False)
            imsave(out / "masks" / name, (mask * 255).astype(np.uint8), check_contrast=False)
            rows.append(
                dict(
                    id=name[:-4],
                    image=f"images/{name}",
                    mask=f"masks/{name}",
                    label=cls,
                    group=f"p{p:03d}",
                    synthetic="yes",
                )
            )
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    return out / "manifest.csv"
