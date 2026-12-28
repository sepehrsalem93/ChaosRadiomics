from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from roi_complexity import data, experiment, historical
from roi_complexity import evaluate as ev
from roi_complexity import selection as sel
from roi_complexity.cli import main

CONFIGS = Path(__file__).parents[1] / "configs"
SMALL = {"method": "nsga2", "objective": "knn", "n_features": 4, "pop_size": 6, "iterations": 2}
QUICK = {"folds": 3, "repeats": 1, "bootstrap": 30}


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("exp")
    return d, data.make_demo(d / "data", patients=12, slices=2)


def table(n=60, groups=20, seed=0, shift=1.0, start=0):
    rng = np.random.default_rng(seed)
    g = np.arange(n) % groups
    y = g % 2
    df = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"shape.f{i}" for i in range(5)])
    df["shape.f0"] += shift * y
    df.insert(0, "id", [f"i{start + i}" for i in range(n)])
    df.insert(1, "group", [f"g{start + v}" for v in g])
    df.insert(2, "label", np.where(y == 1, "pos", "neg"))
    return df


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_configs_are_valid(path):
    if path.stem in ("default", "with_legacy"):
        pytest.skip("configuration of the 'run' command")
    experiment.load_config(path)


@pytest.mark.parametrize("mode", experiment.MODES)
def test_every_mode_runs(demo, mode):
    d, manifest = demo
    cfg = {
        "mode": mode,
        "variant": "both",
        "positive": "irregular",
        "models": ["matlab_knn", "patternnet+validation"],
        "historical": {"runs": 2, "folds": 3}
        | ({"selection": SMALL} if mode == "melanoma_2023" else {}),
        "modern": QUICK | ({"selection": SMALL} if mode == "melanoma_2023" else {}),
    }
    res, errors = experiment.run(manifest, cfg, d / mode, n_jobs=2)
    assert errors.empty
    out = d / mode
    assert "SYNTHETIC DATA" in (out / "report.md").read_text()
    for f in ("report.md", "metrics.csv", "roc.pdf", "table_modern.tex", "runtime.csv", "run.json"):
        assert (out / f).stat().st_size > 0, f
    assert (out / "historical_metrics.csv").exists() == (mode in experiment.PAPER_MODELS)
    if mode == "melanoma_2023":
        front = pd.read_csv(out / "historical_pareto_front.csv")
        assert front["chosen"].sum() == res["historical"]["features"].nunique()
        assert (out / "selection_frequency.csv").exists()
    if mode == "compare_brain":
        diff = pd.read_csv(out / "paired_differences.csv")
        assert {"brain_2020_source:combined", "brain_2020_text:combined"} <= set(diff["set_b"])
    if mode == "enhanced":
        assert (out / "ablation.csv").exists()


def test_melanoma_with_oracm_on_dark_lesions(tmp_path):
    m = data.make_demo(tmp_path / "d", patients=8, slices=1, skin=True)
    cfg = {"mode": "melanoma_2023", "segmentation": "oracm", "positive": "irregular"}
    table, timing, errors = experiment.extract(data.load_manifest(m), experiment.load_config(cfg))
    assert errors.empty and timing["dice"].min() > 0.9 and len(table) == 8


def test_repeat_run_is_identical(demo):
    d, manifest = demo
    cfg = {"mode": "melanoma_2023", "positive": "irregular", "models": ["patternnet"]}
    cfg |= {"historical": {"folds": 3, "selection": SMALL}, "modern": QUICK | {"selection": SMALL}}
    for name, jobs in (("r1", 1), ("r2", 2)):
        experiment.run(manifest, cfg, d / name, jobs)
    varies = {"runtime.csv", "runtime.md", "run.json"}
    names = {f.name for f in (d / "r1").iterdir()} - varies
    assert len(names) > 10
    for n in names:
        assert (d / "r1" / n).read_bytes() == (d / "r2" / n).read_bytes(), n


def test_shards_and_merge_equal_a_single_run(demo, tmp_path):
    d, manifest = demo
    cfg = tmp_path / "c.yaml"
    cfg.write_text("{mode: brain_2020, positive: irregular}")
    for k in (1, 2, 3):
        args = ["shard", str(cfg), str(manifest), f"{k}/3", "--out", str(tmp_path / "s")]
        assert main([*args, "--jobs", "1"]) == 0
    merge = ["merge", str(tmp_path / "s"), str(manifest), "--out", str(tmp_path / "f.csv")]
    assert main(merge) == 0
    whole = experiment.extract(data.load_manifest(manifest), experiment.load_config(cfg))[0]
    got = pd.read_csv(tmp_path / "f.csv")
    assert list(got["id"]) == list(whole["id"])
    np.testing.assert_allclose(got.iloc[:, 6:], whole.iloc[:, 6:], rtol=1e-8)
    # Shards of another configuration, or of an older manifest, are refused.
    other = tmp_path / "o.yaml"
    other.write_text("{mode: brain_2020, variant: text, positive: irregular}")
    good = (tmp_path / "s" / "features_0002_of_0003.csv").read_text()
    args = ["shard", str(other), str(manifest), "2/3", "--out", str(tmp_path / "s"), "--jobs", "1"]
    assert main(args) == 0 and main(merge) == 1
    (tmp_path / "s" / "features_0002_of_0003.csv").write_text(good.replace("irregular", "x"))
    assert main(merge) == 1
    next((tmp_path / "s").glob("features_0002*")).unlink()
    assert main(merge) == 1  # an incomplete set is refused


def test_selection_and_tuning_only_see_training_groups(monkeypatch):
    """Record what reaches the selector and compare it with the test folds."""
    df, seen = ev.in_id_order(table()), []
    y = (df["label"] == "pos").to_numpy()
    g = pd.factorize(df["group"])[0]
    x = df[[c for c in df if "." in c]].to_numpy(float)
    real = sel.select_features

    def spy(xs, ys, **kw):
        seen.append({tuple(r) for r in xs})
        return real(xs, ys, **kw)

    monkeypatch.setattr(ev, "select_features", spy)
    ev.evaluate(
        df, models=("logistic",), folds=5, repeats=1, bootstrap=5, selection=SMALL, tune=True
    )
    assert len(seen) == 5
    for rows, (tr, te) in zip(seen, ev._splits(y.astype(int), g, 5, 0, "group")):
        assert rows == {tuple(r) for r in x[tr]}
        assert not rows & {tuple(r) for r in x[te]}


def test_global_selection_inflates_noise_and_nested_selection_does_not():
    how = {"method": "nsga2", "objective": "logistic", "n_features": 8}
    leaky, safe = [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame(rng.normal(size=(60, 40)), columns=[f"shape.f{i}" for i in range(40)])
        df.insert(0, "id", [str(i) for i in range(60)])
        df.insert(1, "group", df["id"])
        df.insert(2, "label", np.where(np.arange(60) % 2, "pos", "neg"))
        a = historical.selection_then_kfold(df, ["logistic"], "pos", selection=how)[0]
        b = ev.evaluate(df, models=("logistic",), repeats=1, bootstrap=5, selection=how)[0]
        leaky.append(a["balanced_accuracy_mean"][0])
        safe.append(b["balanced_accuracy"][0])
    assert np.mean(safe) == pytest.approx(0.5, abs=0.1)
    assert np.mean(leaky) > np.mean(safe) + 0.08


def test_weighted_auc():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 80), np.round(rng.normal(size=80), 1)
    w = rng.integers(0, 4, (5, 80))
    want = [roc_auc_score(y, s, sample_weight=v) for v in w]
    np.testing.assert_allclose(ev.weighted_auc(y, s, w), want)


def test_confidence_interval_covers_the_estimate():
    s, _, _ = ev.evaluate(table(), models=("logistic",), bootstrap=200)
    for m in ev.METRICS:
        assert s[f"{m}_lo"][0] <= s[m][0] <= s[f"{m}_hi"][0], m


def test_external_validation():
    train, test = table(), table(seed=1, start=100)
    s, p, classes = ev.external_validation(train, test, models=("logistic",), positive="pos")
    assert classes == ["neg", "pos"] and len(p) == 60 and s["auc"][0] > 0.6
    for t, message in (
        (train, "ids or groups"),
        (train.assign(id=train["id"].str.upper() + "_downsampled", group=test["group"]), "ids or"),
        (train.assign(id=test["id"], group=test["group"]), "identical features"),
        (test[test["label"] == "pos"], "every class"),
    ):
        with pytest.raises(ValueError, match=message):
            ev.external_validation(train, t, models=("logistic",))
    a, b = train.assign(extraction="x"), test.assign(extraction="y")
    with pytest.raises(ValueError, match="different settings"):
        ev.external_validation(a, b, models=("logistic",))
    odd = test.assign(label="other")
    with pytest.raises(ValueError, match="not present"):
        ev.external_validation(train, odd, models=("logistic",))


def test_holdout_protocol_uses_the_published_sizes():
    s, runs, _ = historical.repeated_holdout(table(), ["matlab_knn"], "pos", runs=4)
    assert len(runs) == 4
    assert (runs["accuracy"] * 12 % 1).round(9).isin([0, 1]).all()  # 12 of 60 test images


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"mode": "x"}, "mode must"),
        ({"mode": "enhanced", "protocols": ["historical"]}, "only for the two published"),
        ({"mode": "enhanced", "modern": {"fold": 3}}, "fold"),
        ({"mode": "enhanced", "models": ["cnn"]}, "unknown models"),
        ({"mode": "enhanced", "speed": 1}, "speed"),
        ({"mode": "enhanced", "features": {"waveet": "db4"}}, "waveet"),
        ({"mode": "enhanced", "modern": {"folds": 1}}, "modern.folds"),
        ({"mode": "enhanced", "models": []}, "empty"),
        ({"mode": "enhanced", "sets": ["nope"]}, "unknown feature sets"),
        ({"mode": "enhanced", "modern": {"selection": {"popsize": 6}}}, "popsize"),
        (
            {"mode": "enhanced", "modern": {"selection": {"method": "ga", "n_features": 8}}},
            "itself",
        ),
        ({"mode": "brain_2020", "historical": {"selection": SMALL}}, "melanoma_2023"),
    ],
)
def test_bad_configs(bad, message):
    with pytest.raises(ValueError, match=message):
        experiment.load_config(bad)


def test_disease_is_the_default_positive_class():
    for a, b in (("melanoma", "non_melanoma"), ("glioma", "meningioma")):
        assert ev.encode_labels(pd.Series([a, b]))[1] == [b, a]


def test_network_objective_keeps_groups_together():
    y, g = np.repeat([0, 1], 30), np.arange(60) // 3
    t = sel.NetworkError(np.zeros((60, 2)), y, 0, g).test
    assert not set(g[t]) & set(g[~t]) and 6 <= t.sum() <= 18


def test_corrected_interval():
    v = np.array([0.7, 0.8, 0.9, 0.8, 0.75])
    lo, hi = ev.corrected_interval(v, v.mean(), 5)
    half = 2.7764451 * np.sqrt(1 / 5 + 1 / 4) * v.std(ddof=1)
    assert (hi - lo) / 2 == pytest.approx(half)


def test_more_shards_than_images(demo, tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("{mode: brain_2020, positive: irregular}")
    m = pd.read_csv(demo[1]).head(2)
    for c in ("image", "mask"):
        m[c] = [str(demo[1].parent / v) for v in m[c]]
    m.to_csv(tmp_path / "m.csv", index=False)
    common = ["--out", str(tmp_path / "s"), "--jobs", "1"]
    for k in (1, 2, 3):
        assert main(["shard", str(cfg), str(tmp_path / "m.csv"), f"{k}/3", *common]) == 0
    out = ["--out", str(tmp_path / "f.csv")]
    assert main(["merge", str(tmp_path / "s"), str(tmp_path / "m.csv"), *out]) == 0
    assert len(pd.read_csv(tmp_path / "f.csv")) == 2


def test_results_do_not_depend_on_row_order():
    df = table()
    kw = dict(models=("knn", "logistic"), repeats=2, bootstrap=20)
    a = ev.evaluate(df, **kw)[0]
    b = ev.evaluate(df.sample(frac=1, random_state=0), **kw)[0]
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)


def test_old_results_are_removed(demo, tmp_path):
    out = tmp_path / "o"
    cfg = {"mode": "brain_2020", "positive": "irregular", "models": ["matlab_knn"]}
    cfg |= {"historical": {"runs": 2}, "modern": QUICK}
    experiment.run(demo[1], cfg, out)
    assert (out / "metrics_image_level_split.csv").exists()
    experiment.run(demo[1], cfg | {"protocols": ["historical"]}, out)
    assert not (out / "metrics.csv").exists() and not (out / "roc.png").exists()
    assert not (out / "metrics_image_level_split.csv").exists()
