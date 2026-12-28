"""Extract features from a synthetic image and a matching binary mask."""
import csv
import sys

import numpy as np

from roi_complexity import extract_features

y, x = np.mgrid[-64:64, -64:64]
mask = np.hypot(x, y) < 36 + 4 * np.cos(5 * np.arctan2(y, x))
image = 120 + 20 * np.cos(x / 4) + np.random.default_rng(7).normal(0, 5, x.shape)
features = extract_features(image, mask)
writer = csv.DictWriter(sys.stdout, fieldnames=sorted(features))
writer.writeheader()
writer.writerow(features)
