#!/usr/bin/env python3
"""Recompute every number in VALIDATION_REPORT.md.

    python tools/validate.py > validation_numbers.md

Inputs are analytical systems, stored Octave/MATLAB output and synthetic shapes.
None of this is evidence about real images.
"""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from scipy.ndimage import binary_dilation, binary_erosion

from roi_complexity import FeatureConfig, chaos, entropy, extract_features, fractal, legacy
from roi_complexity.data import synthetic_sample
from roi_complexity.published import PAPERS, VARIANTS, published_features
from roi_complexity.reporting import md_table

DATA = Path(__file__).parents[1] / "tests" / "data"
warnings.simplefilter("ignore")


def analytical():
    rng = np.random.default_rng(0)
    x = np.empty(1500)
    x[0] = 0.3
    for i in range(1499):
        x[i + 1] = 4 * x[i] * (1 - x[i])
    x = x[200:]
    a, b, h = 0.1, 0.1, []
    for _ in range(3000):
        a, b = 1 - 1.4 * a * a + b, 0.3 * a
        h.append(a)
    h = np.array(h[500:])
    s = chaos.lyapunov_spectrum(h, 2, 1)
    p = np.array([0, 0.5 + 0.75**0.5 * 1j, 1, 0])
    for _ in range(6):
        q, d = p[:-1], np.diff(p) / 3
        p = np.append(
            np.column_stack([q, q + d, q + d + d * np.exp(1j * np.pi / 3), q + 2 * d]).ravel(), 0
        )
    t = np.linspace(0, 2 * np.pi, 2000)
    w = rng.normal(size=5000)
    rows = [
        ("Largest exponent, logistic map", chaos.lyapunov_spectrum(x, 1, 1)[0], np.log(2)),
        ("Same, Rosenstein", chaos.largest_lyapunov(x, 1, 1, horizon=3, theiler=5), np.log(2)),
        ("Hénon map, first exponent", s[0], 0.419),
        ("Hénon map, second exponent", s[1], -1.623),
        ("Box counting, circle", fractal.contour_box_counting_fd(np.c_[np.cos(t), np.sin(t)]), 1),
        (
            "Box counting, Koch curve",
            fractal.contour_box_counting_fd(np.c_[p.real, p.imag]),
            np.log(4) / np.log(3),
        ),
        ("Higuchi, white noise", fractal.higuchi_fd(w), 2),
        ("Higuchi, Brownian motion", fractal.higuchi_fd(np.cumsum(w)), 1.5),
        ("Permutation entropy, white noise", entropy.permutation_entropy(w), 1),
    ]
    return pd.DataFrame(
        [(n, f"{a:.4f}", f"{b:.4f}", f"{abs(a - b):.4f}") for n, a, b in rows],
        columns=["Quantity", "Computed", "Theory", "Error"],
    )


def octave():
    z = np.load(DATA / "octave_end_to_end.npz")
    rows = []
    for i in range(5):
        f = legacy.main_code_features(z[f"image{i}"], z[f"mask{i}"])
        rel = np.abs(np.array(list(f.values())) - z["features"][i]) / np.abs(z["features"][i])
        rows.append((i, len(rel), f"{rel.max():.1e}", list(f)[rel.argmax()]))
    return pd.DataFrame(rows, columns=["Case", "Features", "Largest relative error", "Feature"])


def matlab_dwt():
    ref = Path(pywt.__file__).parent / "tests/data/dwt_matlabR2012a_result.npz"
    if not ref.exists():
        return "PyWavelets was installed without its MATLAB reference data."
    from pywt.tests.test_matlab_compatibility import _get_data_sizes, wavelets

    z, rng, worst = np.load(ref), np.random.RandomState(1234), 0.0
    for name in wavelets:
        for n in _get_data_sizes(pywt.Wavelet(name)):
            x = rng.randn(n)
            if name == "db4":
                a, d = pywt.dwt(x, "db4", "symmetric")
                worst = max(worst, np.abs(a - z[f"sym_db4_{n}_ma"].ravel()).max())
                worst = max(worst, np.abs(d - z[f"sym_db4_{n}_md"].ravel()).max())
    return f"Largest absolute difference from MATLAB R2012a `dwt`, db4, mode sym: {worst:.1e}"


def families(img, mask):
    out = {}
    for p in PAPERS:
        for v in VARIANTS:
            out |= published_features(p, img, mask, v)
    return out | extract_features(img, mask)


def stability(n=12):
    """Median relative change of each feature under changes that keep the object."""
    changes = {
        "noise 1e-6": lambda a, m, r: (a + r.normal(0, 1e-6, a.shape), m),
        "noise 1% of SD": lambda a, m, r: (a + r.normal(0, 0.01 * a[m].std(), a.shape), m),
        "rotation 90°": lambda a, m, r: (np.rot90(a).copy(), np.rot90(m).copy()),
        "mask -1 px": lambda a, m, r: (a, binary_erosion(m)),
        "mask +1 px": lambda a, m, r: (a, binary_dilation(m)),
    }
    rows = []
    for s in range(n):
        rng = np.random.default_rng([11, s])
        img, mask = synthetic_sample(rng.uniform(0.03, 0.08), rng.uniform(0.4, 1), rng)
        img = img.astype(float)
        base = families(img, mask)
        for name, f in changes.items():
            new = families(*f(img, mask, rng))
            rows += [(k.split(".")[0], k, name, base[k], new[k]) for k in base]
    df = pd.DataFrame(rows, columns=["family", "feature", "change", "a", "b"])
    sd = df.groupby("feature")["a"].transform("std")
    # In units of the spread between objects: 1 = as large as a real difference.
    df["delta"] = (df["b"] - df["a"]).abs() / sd.where(sd > 0)
    per = df.groupby(["family", "change", "feature"])["delta"].median()
    fam = per.groupby(["family", "change"]).median().unstack()[list(changes)]
    worst = per.unstack("change")
    return fam, worst


def runtime():
    rows = []
    for size in (160, 320, 640):
        rng = np.random.default_rng(3)
        img, mask = synthetic_sample(0.05, 0.7, rng)
        k = size // 160
        img, mask = np.kron(img, np.ones((k, k))), np.kron(mask, np.ones((k, k))) > 0
        img = np.round(img + rng.normal(0, 5, img.shape))
        row = [size, int(mask.sum())]
        jobs = [(p, v) for p in PAPERS for v in VARIANTS]
        for p, v in jobs:
            t = time.perf_counter()
            published_features(p, img, mask, v)
            row.append(f"{time.perf_counter() - t:.2f}")
        t = time.perf_counter()
        extract_features(img, mask, FeatureConfig())
        row.append(f"{time.perf_counter() - t:.2f}")
        rows.append(row)
    names = [f"{p} {v}" for p in PAPERS for v in VARIANTS]
    return pd.DataFrame(rows, columns=["Image side", "Mask pixels", *names, "enhanced"])


def main():
    print("## Analytical systems\n\n" + md_table(analytical()))
    print("\n## Original MATLAB functions in GNU Octave\n\n" + md_table(octave()))
    print("\n## Wavelet transform\n\n" + matlab_dwt())
    fam, per = stability()
    print("\n## Stability\n")
    print("Median change over 12 synthetic objects, in units of the SD between objects.\n")
    print(md_table(fam.map(lambda v: f"{v:.3f}").reset_index()))
    for c in ("noise 1e-6", "rotation 90°"):
        bad = per[c][per[c] > 0.05].sort_values(ascending=False)
        text = ", ".join(f"`{k[1]}` ({v:.2f})" for k, v in bad.items())
        print(f"\nChange above 0.05 SD under *{c}*: {text or 'none'}.")
    print("\n## Runtime, seconds per image\n")
    runtime()  # compile
    print(md_table(runtime()))


if __name__ == "__main__":
    main()
