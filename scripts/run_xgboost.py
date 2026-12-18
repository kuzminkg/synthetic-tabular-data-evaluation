"""Gradient-boosted tree benchmark for copula replacement."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

import run_hyperparameter_sensitivity as shared
from synthrep.data import DEFAULT_FILENAMES, file_sha256, load_dataset
from synthrep.experiment import (
    _positive_probabilities,
    _score_metrics,
    derive_seed,
    development_holdout_split,
)

ROOT = shared.ROOT
XGB_VERSION = "3.1.3"
DATASETS = shared.DATASETS
SEED, FOLDS, REPEATS = shared.SEED, shared.FOLDS, shared.REPEATS
SPLITS = FOLDS * REPEATS
PARAMS = dict(
    objective="binary:logistic",
    booster="gbtree",
    tree_method="hist",
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    min_child_weight=1,
    subsample=1.0,
    colsample_bytree=1.0,
    reg_lambda=1.0,
    reg_alpha=0.0,
    scale_pos_weight=1.0,
    n_jobs=1,
    eval_metric="logloss",
)
KEY = ["dataset", "split_id", "regime", "metric"]


def installed():
    for package in ("xgboost", "xgboost-cpu"):
        try:
            return version(package)
        except PackageNotFoundError:
            pass
    return None


def initialize(data, out, resume, xgb_version):
    # This script owns a separate output directory and never edits the main run.
    manifest = dict(
        seed=SEED,
        folds=FOLDS,
        repeats=REPEATS,
        holdout_size=0.2,
        training_fraction=1.0,
        generator="copula",
        class_weight="balanced",
        parameters=PARAMS,
        script=file_sha256(__file__),
        shared_script=file_sha256(shared.__file__),
        datasets={d: file_sha256(data / DEFAULT_FILENAMES[d]) for d in DATASETS},
        package={p.name: file_sha256(p) for p in sorted(shared.SRC.glob("*.py"))},
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=shared.sklearn.__version__,
        scipy=shared.scipy.__version__,
        xgboost=xgb_version,
    )
    path = out / "run_manifest.json"
    content = json.dumps(manifest, indent=2, sort_keys=True)
    if resume:
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            raise SystemExit(
                "Cannot resume: run manifest, data, settings, code or versions differ."
            )
    else:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(
                "Output directory is not empty. Use --run --resume or a new --out-dir."
            )
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (out / "checkpoints").mkdir(exist_ok=True)


def fit_split(xgb, bundle, X, y, train, valid, split):
    # Reuse the exact preprocessing and generator call from the sensitivity script.
    training, Xv, yv, gen_seed = shared.prepare_split(bundle, X, y, train, valid, split)
    seed = derive_seed(SEED, bundle.name, "xgboost", "model", split)
    rows = []
    for regime, (Xt, yt) in training.items():
        digest = shared.fingerprint(Xt, yt)
        # Equal total weight per class. The validation observations keep unit weight.
        weights = compute_sample_weight("balanced", yt)
        model = xgb.XGBClassifier(**PARAMS, random_state=seed)
        # No validation labels, early stopping, or tuning enter the model fit.
        model.fit(Xt.to_numpy(), yt.to_numpy(), sample_weight=weights)
        prob = _positive_probabilities(model, Xv.to_numpy(), 1)
        if shared.fingerprint(Xt, yt) != digest:
            raise RuntimeError("The training inputs changed during fitting.")
        for metric, score in _score_metrics(yv, prob).items():
            rows.append(
                dict(
                    dataset=bundle.name,
                    model="xgboost",
                    generator="copula_quantile",
                    training_fraction=1.0,
                    regime=regime,
                    split_id=split,
                    repeat_id=split // FOLDS,
                    fold_id=split % FOLDS,
                    n_train_real=len(train),
                    n_validation=len(valid),
                    training_sha256=digest,
                    generator_seed=gen_seed,
                    model_seed=seed,
                    metric=metric,
                    score=score,
                )
            )
    return pd.DataFrame(rows)


def validate(frame, dataset, split, n_train, n_valid):
    expected = {(r, m) for r in shared.REGIMES for m in shared.METRICS}
    if (
        len(frame) != len(expected)
        or set(zip(frame.regime, frame.metric)) != expected
        or not frame.dataset.eq(dataset).all()
        or not frame.split_id.eq(split).all()
        or not frame.model.eq("xgboost").all()
        or not frame.score.between(0, 1).all()
        or not frame.n_train_real.eq(n_train).all()
        or not frame.n_validation.eq(n_valid).all()
        or not frame.groupby("regime").training_sha256.nunique().eq(1).all()
        or not frame.generator_seed.eq(
            derive_seed(SEED, dataset, "shared", "copula", split)
        ).all()
    ):
        raise ValueError(f"Invalid checkpoint for {dataset} split {split}")


def fit_all(args):
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise SystemExit(
            f"Install XGBoost first: python -m pip install xgboost=={XGB_VERSION}"
        ) from exc
    if xgb.__version__ != XGB_VERSION:
        print(f"Using XGBoost {xgb.__version__}. Tested version: {XGB_VERSION}.")
    out = args.out_dir
    initialize(args.data_dir, out, args.resume, xgb.__version__)
    parts = []
    for name in DATASETS:
        bundle = load_dataset(name, args.data_dir)
        X, X_reserved, y, y_reserved = development_holdout_split(
            bundle, holdout_size=0.20, random_state=SEED
        )
        del X_reserved, y_reserved
        X, y = X.reset_index(drop=True), y.reset_index(drop=True)
        cv = RepeatedStratifiedKFold(
            n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED
        )
        for split, (train, valid) in enumerate(cv.split(X, y)):
            path = out / "checkpoints" / f"{name}_{split:02d}.csv"
            reuse = args.resume and path.is_file()
            print(
                f"{name} split {split+1}/{SPLITS}: {'reuse' if reuse else 'fit'}",
                flush=True,
            )
            if not reuse:
                frame = fit_split(xgb, bundle, X, y, train, valid, split)
                validate(frame, name, split, len(train), len(valid))
                shared.save_csv(frame, path)
            frame = pd.read_csv(path, float_precision="round_trip")
            validate(frame, name, split, len(train), len(valid))
            parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def summarize(scores, label):
    """Calculate differences on the same split before applying the CV correction."""
    expected = pd.MultiIndex.from_product(
        [DATASETS, range(SPLITS), shared.REGIMES, shared.METRICS], names=KEY
    )
    keys = scores.set_index(KEY).index
    if (
        not keys.is_unique
        or len(keys) != len(expected)
        or not expected.isin(keys).all()
        or not scores.score.between(0, 1).all()
    ):
        raise ValueError(f"Incomplete or duplicate scores for {label}.")
    rows = []
    for (dataset, metric), group in scores.groupby(["dataset", "metric"]):
        wide = group.pivot(index="split_id", columns="regime", values="score")
        real, synth = wide["Real-only"], wide["Synthetic-only"]
        n, v = group.n_train_real.mean(), group.n_validation.mean()
        row = dict(
            dataset=dataset,
            metric=metric,
            model=label,
            n_pairs=len(wide),
            mean_real=real.mean(),
            mean_synthetic=synth.mean(),
            **shared.interval(synth - real, n, v),
        )
        if "xgb_score" in group:
            xgb = group.pivot(index="split_id", columns="regime", values="xgb_score")
            contrast = (xgb["Synthetic-only"] - xgb["Real-only"]) - (synth - real)
            row.update(
                {
                    f"xgb_minus_reference_{k}": val
                    for k, val in shared.interval(contrast, n, v).items()
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def compare(out, reference):
    """Verify the matched design before comparing with the two original settings."""

    def manifest(folder):
        return json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))

    a, b = manifest(out), manifest(reference)
    for key in (
        "datasets",
        "seed",
        "folds",
        "repeats",
        "holdout_size",
        "package",
        "numpy",
        "sklearn",
        "pandas",
        "scipy",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Sensitivity and XGBoost runs differ in {key}.")
    if a["shared_script"] != b["script"]:
        raise ValueError("The sensitivity script changed between runs.")
    xgb = pd.read_csv(out / "fold_scores.csv", float_precision="round_trip")
    base = pd.read_csv(reference / "fold_scores.csv", float_precision="round_trip")
    summarize(xgb, "xgboost")
    check = KEY + [
        "n_train_real",
        "n_validation",
        "generator",
        "training_fraction",
        "generator_seed",
        "training_sha256",
    ]
    aligned = []
    for setting in ("LR_C1", "RF_L2"):
        ref = base.loc[base.setting == setting]
        matched = ref.merge(
            xgb[check + ["score"]].rename(columns={"score": "xgb_score"}),
            on=check,
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not matched["_merge"].eq("both").all():
            raise ValueError(
                f"Training samples or split identifiers differ for {setting}."
            )
        aligned.append(summarize(matched, setting))
    shared.save_csv(
        pd.concat(aligned, ignore_index=True), out / "contrast_vs_lr_rf.csv"
    )
    print("LR and RF training hashes matched. Saved contrast_vs_lr_rf.csv.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "results" / "revision_xgboost"
    )
    parser.add_argument(
        "--sensitivity-dir",
        type=Path,
        default=ROOT / "results" / "revision_sensitivity",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--run", action="store_true", help="Fit models and save split checkpoints."
    )
    mode.add_argument(
        "--compare",
        action="store_true",
        help="Compare completed runs without refitting.",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Use with --run after interruption."
    )
    args = parser.parse_args()
    if args.resume and not args.run:
        parser.error("--resume requires --run.")
    if args.out_dir.resolve() == args.sensitivity_dir.resolve():
        parser.error("Choose separate output and sensitivity directories.")
    if args.compare:
        compare(args.out_dir, args.sensitivity_dir)
        return
    print("XGBoost | Real-only vs copula Synthetic-only | Full training fraction")
    print("Datasets:", ", ".join(DATASETS))
    print(
        f"{SPLITS} splits per dataset, {len(DATASETS)*SPLITS*2} fits. Output: {args.out_dir}"
    )
    print("300 trees, depth 6, learning rate 0.05, balanced training weights.")
    print("XGBoost:", installed() or "not installed (needed only for --run)")
    if not args.run:
        print("Preview only. No project data loaded or models fitted.")
        return
    scores = fit_all(args)
    summary = summarize(scores, "xgboost")
    shared.save_csv(scores, args.out_dir / "fold_scores.csv")
    shared.save_csv(summary, args.out_dir / "paired_summary.csv")
    print(f"Saved {len(scores)} scores and {len(summary)} paired summaries.")
    if (args.sensitivity_dir / "fold_scores.csv").is_file():
        compare(args.out_dir, args.sensitivity_dir)
    else:
        print("Run --compare after the sensitivity results are available.")


if __name__ == "__main__":
    main()
