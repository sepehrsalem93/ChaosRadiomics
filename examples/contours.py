"""Compare synthetic boundary profiles using only NumPy and the source checkout."""
import runpy
from pathlib import Path

import numpy as np

fd = runpy.run_path(str(Path(__file__).resolve().parents[1] / "src/roi_complexity/fractal.py"))
angle = np.arange(256) * (2 * np.pi / 256)
base = 40 + 3 * np.cos(3 * angle)
print("profile,higuchi_radius,katz_contour")
for name, radius in [("smooth", base), ("ripples", base + 2 * np.sin(19 * angle))]:
    xy = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    h = fd["higuchi_fd"](radius)
    k = fd["katz_contour_fd"](xy)
    if not np.isfinite([h, k]).all():
        raise ValueError("Nonfinite estimate")
    print(f"{name},{h:.6f},{k:.6f}")
