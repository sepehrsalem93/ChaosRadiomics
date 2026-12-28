import json

import h5py
import numpy as np
import pandas as pd
import pytest

from roi_complexity import data, pipeline
from roi_complexity.cli import main
from roi_complexity.evaluate import _splits, confusion_metrics, evaluate

FAST = """evaluation:
  {folds: 3, repeats: 2, bootstrap: 50, models: [logistic, mlp], positive: irregular}
"""


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    m = data.make_demo(d / "data", patients=12, slices=2)
    (d / "c.yaml").write_text(FAST)
    pipeline.run(m, d / "a", d / "c.yaml", n_jobs=1)
    return d, m


def test_rerun_is_identical_even_in_parallel(demo):
    d, m = demo
    pipeline.run(m, d / "b", d / "c.yaml", n_jobs=2)
    for f in ("features.csv", "metrics.csv", "predictions.csv", "report.md"):
        assert (d / "a" / f).read_bytes() == (d / "b" / f).read_bytes(), f
    assert json.loads((d / "a" / "run.json").read_text())["n_images"] == 24


def test_no_group_crosses_the_split(demo):
    d, _ = demo
    p = pd.read_csv(d / "a" / "predictions.csv")
    folds = p.groupby(["features", "model", "repeat", "group"])["fold"].nunique()
    assert (folds == 1).all()


def test_split_units():
    y, g = np.tile([0, 0, 1, 1], 10), np.repeat(np.arange(20), 2)
    for tr, te in _splits(y, g, 5, 0, "group"):
        assert not set(g[tr]) & set(g[te])


def test_metrics():
    m = confusion_metrics([[8, 2], [1, 9]])
    assert m["accuracy"] == pytest.approx(0.85)
    assert m["sensitivity"] == pytest.approx(0.9)
    assert m["specificity"] == pytest.approx(0.8)
    assert m["precision"] == pytest.approx(9 / 11)


def test_chance_level_on_random_labels():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(rng.normal(size=(n, 10)), columns=[f"shape.f{i}" for i in range(10)])
    df["label"], df["group"] = rng.integers(0, 2, n).astype(str), np.arange(n) // 2
    s, _, _ = evaluate(df, models=("logistic",), bootstrap=50)
    assert s["balanced_accuracy"][0] == pytest.approx(0.5, abs=0.1)


def test_three_classes_and_missing_values():
    rng = np.random.default_rng(0)
    y = np.repeat(["a", "b", "c"], 20)
    df = pd.DataFrame({"shape.x": np.repeat([0, 3, 6], 20) + rng.normal(size=60)})
    df["shape.y"] = np.nan
    df["label"], df["group"] = y, np.arange(60)
    s, _, _ = evaluate(df, bootstrap=20, repeats=1)
    assert len(s) == 6 and s["balanced_accuracy"].min() > 0.8


def test_bad_file_is_reported_not_fatal(demo, tmp_path):
    d, m = demo
    df = data.load_manifest(m)
    df.loc[0, "image"] = "missing.png"
    df.to_csv(tmp_path / "m.csv", index=False)
    _, errors = pipeline.run(tmp_path / "m.csv", tmp_path / "out", d / "c.yaml")
    assert len(errors) == 1
    assert "1 images failed" in (tmp_path / "out" / "report.md").read_text()


def test_too_few_groups_is_an_error(tmp_path, capsys):
    m = data.make_demo(tmp_path, patients=4, slices=2)
    assert main(["run", str(m), "--out", str(tmp_path / "o"), "--jobs", "1"]) == 1
    assert "fewer than the 5 folds" in capsys.readouterr().err


def test_unknown_config_key(tmp_path):
    (tmp_path / "c.yaml").write_text("evaluation: {fold: 3}")
    with pytest.raises(ValueError, match="fold"):
        pipeline.load_config(tmp_path / "c.yaml")


def test_shipped_configs_match_the_defaults():
    from pathlib import Path

    from roi_complexity import FeatureConfig

    root = Path(__file__).parents[1] / "configs"
    cfg = pipeline.load_config(root / "default.yaml")
    assert FeatureConfig(**cfg["features"]) == FeatureConfig()
    assert cfg["evaluation"] == pipeline.DEFAULTS["evaluation"]
    pipeline.load_config(root / "with_legacy.yaml")


def test_figshare_manifest(tmp_path):
    img, mask = data.synthetic_sample(0.05, 0.7, np.random.default_rng(0))
    for i, lab in enumerate((1, 2, 3)):
        with h5py.File(tmp_path / f"{i}.mat", "w") as f:
            g = f.create_group("cjdata")
            g["image"], g["tumorMask"] = img.T.astype("i2"), mask.T.astype("u1")
            g["label"] = np.array([[float(lab)]])
            g["PID"] = np.array([[ord(c)] for c in f"10{i}"], "u2")
    assert main(["figshare", str(tmp_path), "--out", str(tmp_path / "m.csv")]) == 0
    df = data.load_manifest(tmp_path / "m.csv")
    assert list(df["label"]) == ["meningioma", "glioma"] and list(df["group"]) == ["100", "101"]
    np.testing.assert_array_equal(data.read_image(df["image"][0]), img)
    np.testing.assert_array_equal(data.read_mask(df["mask"][0]), mask)


def test_segment_command(demo, tmp_path):
    _, m = demo
    df = data.load_manifest(m).head(2)
    df.drop(columns="mask").to_csv(tmp_path / "m.csv", index=False)
    assert (
        main(["segment", str(tmp_path / "m.csv"), "--out", str(tmp_path / "s"), "--clusters", "2"])
        == 0
    )
    new = data.load_manifest(tmp_path / "s" / "manifest.csv")
    a, b = data.read_mask(new["mask"][0]), data.read_mask(df["mask"][0])
    assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.85
