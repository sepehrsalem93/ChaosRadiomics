"""Command line interface."""

import argparse
import re
import sys
from pathlib import Path

import yaml

from . import __version__


def _parser():
    p = argparse.ArgumentParser(prog="roi-complexity", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="generate synthetic data and run everything on it")
    d.add_argument("--out", default="demo")
    d.add_argument("--jobs", type=int, default=-1)

    r = sub.add_parser("run", help="extract features, cross-validate and write a report")
    r.add_argument("manifest")
    r.add_argument("--out", default="results")
    r.add_argument("--config")
    r.add_argument("--jobs", type=int, default=-1)

    x = sub.add_parser("extract", help="only compute the feature table")
    x.add_argument("manifest")
    x.add_argument("--out", default="features.csv")
    x.add_argument("--config")
    x.add_argument("--jobs", type=int, default=-1)

    e = sub.add_parser("evaluate", help="only cross-validate an existing feature table")
    e.add_argument("features")
    e.add_argument("--out", default="results")
    e.add_argument("--config")
    e.add_argument("--jobs", type=int, default=-1)

    f = sub.add_parser("figshare", help="build a manifest for the figshare brain-tumour data")
    f.add_argument("folder")
    f.add_argument("--out", default="manifest.csv")
    f.add_argument("--classes", nargs="+", default=["meningioma", "glioma"])
    f.add_argument("--subset", type=int, help="random subset, balanced over the classes")
    f.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("segment", help="write fuzzy C-means masks for images without masks")
    s.add_argument("manifest")
    s.add_argument("--out", default="segmented")
    s.add_argument("--clusters", type=int, default=4, help="number of intensity groups")

    j = sub.add_parser("experiment", help="run a published, enhanced or comparison experiment")
    j.add_argument("config", help="YAML file, e.g. configs/brain_2020.yaml")
    j.add_argument("manifest", nargs="?")
    j.add_argument("--features", help="use this feature table instead of a manifest")
    j.add_argument("--out", default="results")
    j.add_argument("--jobs", type=int, default=-1)

    k = sub.add_parser("shard", help="extract features for part of a manifest (job arrays)")
    k.add_argument("config")
    k.add_argument("manifest")
    k.add_argument("shard", help="k/n, for example 3/20")
    k.add_argument("--out", required=True, help="folder for the partial tables")
    k.add_argument("--jobs", type=int, default=-1)

    g = sub.add_parser("merge", help="combine the partial tables of 'shard'")
    g.add_argument("folder")
    g.add_argument("manifest")
    g.add_argument("--out", default="features.csv")

    v = sub.add_parser("external", help="train on one feature table, test on another")
    v.add_argument("config")
    v.add_argument("train")
    v.add_argument("test")
    v.add_argument("--out", default="external")

    h = sub.add_parser("ph2", help="build a manifest for PH2")
    h.add_argument("folder")
    h.add_argument("--out", default="ph2.csv")

    i = sub.add_parser("isic", help="build a manifest for ISIC challenge data or HAM10000")
    i.add_argument("images")
    i.add_argument("labels")
    i.add_argument("--masks")
    i.add_argument("--groupings")
    i.add_argument("--melanocytic-only", action="store_true")
    i.add_argument("--out", default="isic.csv")
    return p


def _finish(out, errors):
    print(f"Report: {Path(out) / 'report.md'}")
    if len(errors):
        print(f"WARNING: {len(errors)} images failed; see {Path(out) / 'errors.csv'}")


def main(argv=None):
    a = _parser().parse_args(argv)
    from . import data, pipeline

    try:
        if a.command == "demo":
            m = data.make_demo(Path(a.out) / "data")
            cfg = Path(a.out) / "config.yaml"
            cfg.write_text("evaluation:\n  positive: irregular\n")
            res = Path(a.out) / "results"
            _finish(res, pipeline.run(m, res, cfg, a.jobs)[1])
        elif a.command == "run":
            _finish(a.out, pipeline.run(a.manifest, a.out, a.config, a.jobs)[1])
        elif a.command == "extract":
            cfg = pipeline.load_config(a.config)
            manifest = data.load_manifest(a.manifest)
            if "group" not in manifest:
                print("WARNING: no 'group' column; each image is treated as independent")
            table, errors = pipeline.extract_table(manifest, cfg, a.jobs)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(a.out, index=False, float_format="%.10g")
            print(f"{len(table)} images -> {a.out}")
            for r in errors.itertuples():
                print(f"FAILED {r.id}: {r.error}", file=sys.stderr)
        elif a.command == "evaluate":
            table = pipeline.read_features(a.features)
            has_groups = "group" in table and not table["group"].equals(table["id"])
            cfg = pipeline.load_config(a.config)
            pipeline.run_evaluation(table, cfg, a.out, has_groups=has_groups, n_jobs=a.jobs)
            _finish(a.out, [])
        elif a.command == "figshare":
            from . import datasets

            df = datasets.figshare_brain(a.folder, a.out, tuple(a.classes), a.subset, a.seed)
            print(f"{len(df)} images, {df['group'].nunique()} patients -> {a.out}")
        elif a.command in ("ph2", "isic"):
            from . import datasets

            if a.command == "ph2":
                df = datasets.ph2(a.folder, a.out)
            else:
                df = datasets.isic(
                    a.images, a.labels, a.out, a.masks, a.groupings, a.melanocytic_only
                )
            n = df["label"].value_counts().to_dict()
            print(f"{len(df)} images {n}, {df['group'].nunique()} groups -> {a.out}")
        elif a.command in ("experiment", "shard", "merge", "external"):
            _experiment(a)
        elif a.command == "segment":
            _segment(a)
    except (ValueError, RuntimeError, OSError, yaml.YAMLError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _experiment(a):
    import pandas as pd

    from . import data, experiment, pipeline

    if a.command == "experiment":
        if bool(a.manifest) == bool(a.features):
            raise ValueError("give either a manifest or --features")
        if a.manifest:
            _finish(a.out, experiment.run(a.manifest, a.config, a.out, a.jobs)[1])
            return
        cfg = experiment.load_config(a.config)
        table = pipeline.read_features(a.features)
        _, clock = experiment.analyse(
            table,
            cfg,
            a.out,
            a.jobs,
            not experiment._own_groups(table),
            n_failed=experiment._failures(a.features),
        )
        experiment._write_json(
            Path(a.out) / "run.json",
            experiment._record(cfg, clock, features_sha256=experiment._sha(a.features)),
        )
        _finish(a.out, [])
    elif a.command == "shard":
        k, n = (int(v) for v in a.shard.split("/"))
        cfg = experiment.load_config(a.config)
        parts = experiment.extract(data.load_manifest(a.manifest), cfg, a.jobs, (k, n))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, t in zip(("features", "runtime", "errors"), parts):
            t.to_csv(out / f"{name}_{k:04d}_of_{n:04d}.csv", index=False, float_format="%.10g")
        print(f"shard {k}/{n}: {len(parts[0])} images, {len(parts[2])} failed")
    elif a.command == "merge":
        files = sorted(Path(a.folder).glob("features_*_of_*.csv"))
        totals = {f.stem.split("_of_")[1] for f in files}
        if len(totals) != 1 or len(files) != int(next(iter(totals), 0)):
            raise ValueError(f"expected one complete set of shards, found {len(files)} files")
        parts = [pipeline.read_features(f) for f in files]
        table = pd.concat([t for t in parts if len(t)] or parts[:1])
        bad = pd.concat(
            [pd.read_csv(f, dtype=str) for f in sorted(Path(a.folder).glob("errors_*_of_*.csv"))]
        )
        if table.empty:
            raise ValueError("no shard contains any processed image")
        manifest = data.load_manifest(a.manifest)
        order = manifest["id"]
        lost = set(order) - set(table["id"]) - set(bad["id"])
        if lost or table["id"].duplicated().any() or set(table["id"]) - set(order):
            raise ValueError(f"shards do not match the manifest ({len(lost)} images missing)")
        if table["extraction"].nunique() != 1:
            raise ValueError("shards were made with different configurations; extract them again")
        now = manifest.set_index("id").loc[table["id"]]
        for col in ("label", "group"):
            if col in now and (now[col].to_numpy() != table[col].to_numpy()).any():
                raise ValueError(f"the '{col}' values changed after extraction; extract again")
        table = table.set_index("id").loc[[i for i in order if i in set(table["id"])]]
        table.copy().reset_index().to_csv(a.out, index=False)
        bad.to_csv(Path(a.out).with_name("errors.csv"), index=False)
        print(f"{len(table)} images, {len(bad)} failed -> {a.out}")
    else:
        s = experiment.run_external(a.train, a.test, a.config, a.out)
        print(f"{len(s)} models -> {Path(a.out) / 'report.md'}")


def _segment(a):
    import numpy as np
    from skimage.io import imsave

    from . import data
    from .segment import segment_brightest

    df = data.load_manifest(a.manifest)
    out = Path(a.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    paths = []
    failed = 0
    for i, r in enumerate(df.itertuples()):
        try:
            mask = segment_brightest(data.read_image(r.image), a.clusters)
        except (ValueError, OSError) as e:
            print(f"FAILED {r.id}: {e}", file=sys.stderr)
            paths.append(None)
            failed += 1
            continue
        paths.append(f"masks/{i:05d}_{re.sub(r'[^A-Za-z0-9._-]', '_', r.id)}.png")
        imsave(out / paths[-1], (mask * 255).astype(np.uint8), check_contrast=False)
    df = df.assign(mask=paths).dropna(subset="mask")
    if df.empty:
        raise ValueError("no image could be segmented")
    df.to_csv(out / "manifest.csv", index=False)
    print(f"{len(df)} masks, {failed} failed -> {out / 'manifest.csv'}. Inspect them before use.")


if __name__ == "__main__":
    sys.exit(main())
