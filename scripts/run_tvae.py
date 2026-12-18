"""
TVAE comparison on Give Me Some Credit
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATASET = "give_me_credit"
SEED = 42
FOLDS = 5
FRACTIONS = (1.0, 0.10)
EPOCHS = 300
BATCH = 500
MODELS = ("logreg", "random_forest", "xgboost")
REGIMES = ("Real-only", "Copula-only", "TVAE-only")
CONTINUOUS = ("RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome")
DISCRETE = (
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
)
FILES = (
    HERE / "run_hyperparameter_sensitivity.py",
    HERE / "run_xgboost.py",
    ROOT / "src" / "synthrep" / "experiment.py",
)
PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "xgboost",
    "torch",
    "ctgan",
    "rdt",
)


def inventory():
    result = {}
    for name in (*PACKAGES, "xgboost-cpu"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    if result.pop("xgboost-cpu") and not result["xgboost"]:
        result["xgboost"] = version("xgboost-cpu")
    return result


def preview(out):
    print("Give Me Some Credit | Real-only, Copula-only, TVAE-only")
    print("10% and 100% of training fold | 5 matched folds | 300 epochs | CPU")
    print("20 TVAE fits and 90 classifier fits for the complete study.")
    print("Output:", out)
    print("Python:", platform.python_version(), platform.system(), platform.machine())
    print("Interpreter:", sys.executable)
    packages = inventory()
    for name, value in packages.items():
        print(f"  {name}: {value or 'missing'}")
    missing = [p for p in FILES if not p.is_file()]
    for p in missing:
        print("Missing project file:", p)
    if not missing:
        print("Project files: found")
    return packages, missing


def atomic_json(path, obj):
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def initialize(args, packages, bundle):
    out = args.out_dir
    manifest = dict(
        dataset=DATASET,
        source_sha256=file_sha256(bundle.source_path),
        code={
            p.name: file_sha256(p)
            for p in [Path(__file__), *FILES[:2], *sorted(shared.SRC.glob("*.py"))]
        },
        python=platform.python_version(),
        platform=platform.system(),
        packages=packages,
        seed=SEED,
        training_fractions=list(FRACTIONS),
        folds=FOLDS,
        holdout_size=0.2,
        continuous=list(CONTINUOUS),
        discrete=list(DISCRETE),
        epochs=EPOCHS,
        batch_size=BATCH,
        xgboost=boost.PARAMS,
        model_names=list(MODELS),
    )
    path = out / "run_manifest.json"
    if args.resume:
        if (
            not path.is_file()
            or json.loads(path.read_text(encoding="utf-8")) != manifest
        ):
            raise SystemExit(
                "Resume refused. Verify the folder, source, data and package versions."
            )
    else:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(
                "Output folder is nonempty. Use --run --resume or choose a new --out-dir."
            )
        out.mkdir(exist_ok=True, parents=True)
        atomic_json(path, manifest)
    (out / "checkpoints").mkdir(exist_ok=True)


def synthesize(T, labels, split, q):
    """One TVAE per class, keeping the original number of rows in each class."""
    blocks, targets, audit = [], [], []
    for cls in (0, 1):
        subset = T.loc[labels.eq(cls)].reset_index(drop=True)
        seed = derive_seed(SEED, DATASET, "shared", "tvae", split, cls)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"  Class {cls}: fitting TVAE on {len(subset):,} rows...", flush=True)
        start = time.perf_counter()
        generator = TVAE(
            embedding_dim=128,
            compress_dims=(128, 128),
            decompress_dims=(128, 128),
            epochs=EPOCHS,
            batch_size=BATCH,
            loss_factor=2,
            l2scale=1e-5,
            enable_gpu=False,
        )
        generator.set_random_state(seed)
        generator.fit(subset, discrete_columns=list(DISCRETE))
        losses = generator.loss_values["Loss"].to_numpy(dtype=float)
        if (
            len(losses) != EPOCHS * math.ceil(len(subset) / BATCH)
            or not np.isfinite(losses).all()
        ):
            raise RuntimeError(f"Invalid or incomplete TVAE training for class {cls}.")
        fake = generator.sample(len(subset)).loc[:, T.columns].reset_index(drop=True)
        if len(fake) != len(subset) or not np.isfinite(fake.to_numpy()).all():
            raise ValueError("Invalid generated shape or nonfinite features.")
        if any(not fake[c].isin(subset[c]).all() for c in DISCRETE):
            raise ValueError("TVAE produced an unseen discrete level.")
        elapsed = time.perf_counter() - start
        print(
            f"  Class {cls}: fit and generation finished in {elapsed:.1f} s.",
            flush=True,
        )
        blocks.append(fake)
        targets.append(np.full(len(fake), cls, dtype=int))
        audit.append(
            dict(
                training_fraction=q,
                split_id=split,
                label=cls,
                seed=seed,
                n_real=len(subset),
                n_generated=len(fake),
                batches=len(losses),
                last_batch_loss=float(losses[-1]),
                seconds=elapsed,
            )
        )
    return (
        pd.concat(blocks, ignore_index=True),
        pd.Series(np.concatenate(targets)),
        audit,
    )


def score_model(name, seed, X, y, Xv, yv):
    if name == "xgboost":
        learner = xgb.XGBClassifier(**boost.PARAMS, random_state=seed)
        learner.fit(
            X.to_numpy(),
            y.to_numpy(),
            sample_weight=compute_sample_weight("balanced", y),
        )
        prob = _positive_probabilities(learner, Xv.to_numpy(), 1)
    else:
        learner = make_model(name, random_state=seed)
        if name == "random_forest":
            learner.set_params(n_estimators=300, min_samples_leaf=2, n_jobs=1)
        learner.fit(X, y)
        prob = _positive_probabilities(learner, Xv, 1)
    scores = _score_metrics(yv, prob)
    return dict(AP=float(scores["AUPRC"]), AUROC=float(scores["AUROC"]))


def fit_cell(bundle, X, y, train, valid, split, q):
    start = time.perf_counter()
    x, labels = stratified_fraction_subset(
        X.iloc[train],
        y.iloc[train],
        q,
        random_state=derive_seed(SEED, DATASET, "subset", split),
    )
    seed = derive_seed(SEED, DATASET, "preprocess", split)
    prep = FoldPreprocessor(
        bundle.categorical_columns,
        bundle.numeric_columns,
        replace(PreprocessConfig(), random_state=seed),
    )
    T = prep.fit_transform(x, labels)
    Xv = prep.transform(X.iloc[valid])
    yv = y.iloc[valid].reset_index(drop=True)
    # Use the same copula seed and first draw as the main and sensitivity runs.
    copula_seed = derive_seed(SEED, DATASET, "shared", "copula", split)
    copula, _ = make_generator("copula", random_state=copula_seed)
    sample = copula.fit(T, labels).sample(len(T))
    fake, targets, audit = synthesize(T, labels, split, q)
    training = {
        "Real-only": (T, labels),
        "Copula-only": (sample.X, sample.y),
        "TVAE-only": (fake, targets),
    }
    rows, diagnostics = [], []
    for regime, (A, w) in training.items():
        if not np.array_equal(np.bincount(w), np.bincount(labels)):
            raise ValueError("The class counts changed during generation.")
        digest = shared.fingerprint(A, w)
        # All diagnostics refer to the preprocessed feature space.
        for cls in (0, 1):
            frame = A.loc[w.eq(cls)]
            for col in frame:
                series = frame[col]
                diagnostics.append(
                    dict(
                        training_fraction=q,
                        split_id=split,
                        regime=regime,
                        label=cls,
                        feature=col,
                        distinct_values=int(series.nunique()),
                        mode_share=float(series.value_counts(normalize=True).iloc[0]),
                        std=float(series.std(ddof=1)),
                    )
                )
        for name in MODELS:
            model_seed = derive_seed(SEED, DATASET, name, "model", split)
            scores = score_model(name, model_seed, A, w, Xv, yv)
            if digest != shared.fingerprint(A, w):
                raise RuntimeError("An estimator changed its training inputs.")
            rows.append(
                dict(
                    dataset=DATASET,
                    training_fraction=q,
                    split_id=split,
                    model=name,
                    regime=regime,
                    n_train=len(w),
                    n_positive=int(w.sum()),
                    n_validation=len(yv),
                    n_val_positive=int(yv.sum()),
                    training_sha256=digest,
                    model_seed=model_seed,
                    copula_seed=copula_seed,
                    **scores,
                )
            )
    return dict(
        scores=rows,
        synthesis=audit,
        diagnostics=diagnostics,
        seconds=time.perf_counter() - start,
    )


def validate(cell, split, q):
    rows = cell["scores"]
    pairs = {(name, regime) for name in MODELS for regime in REGIMES}
    if (
        len(rows) != len(pairs)
        or {(r["model"], r["regime"]) for r in rows} != pairs
        or len(cell["synthesis"]) != 2
        or len(cell["diagnostics"]) != 60
        or any(r["split_id"] != split or r["training_fraction"] != q for r in rows)
        or any(not 0 <= r[m] <= 1 for r in rows for m in ("AP", "AUROC"))
    ):
        raise ValueError(f"Invalid checkpoint for split {split}, fraction {q}.")
    for regime in REGIMES:
        if len({r["training_sha256"] for r in rows if r["regime"] == regime}) != 1:
            raise ValueError("Classifiers received different training samples.")


def summarize(cells, out):
    scores = pd.DataFrame([row for c in cells for row in c["scores"]])
    results = []
    for (q, name), part in scores.groupby(["training_fraction", "model"]):
        for metric in ("AP", "AUROC"):
            wide = part.pivot(index="split_id", columns="regime", values=metric)
            if len(wide) != FOLDS or wide.isna().any().any():
                raise ValueError("Missing fold scores.")
            for candidate in REGIMES[1:]:
                diff = wide[candidate] - wide["Real-only"]
                results.append(
                    dict(
                        training_fraction=q,
                        model=name,
                        metric=metric,
                        candidate=candidate,
                        mean_real=wide["Real-only"].mean(),
                        mean_generated=wide[candidate].mean(),
                        mean_delta=diff.mean(),
                        sd_delta=diff.std(ddof=1),
                        min_delta=diff.min(),
                        max_delta=diff.max(),
                        n_positive=int((diff > 0).sum()),
                        n_pairs=len(diff),
                    )
                )
    shared.save_csv(scores, out / "fold_scores.csv")
    for key in ("synthesis", "diagnostics"):
        shared.save_csv(
            pd.DataFrame([r for c in cells for r in c[key]]), out / f"{key}.csv"
        )
    shared.save_csv(pd.DataFrame(results), out / "paired_summary.csv")
    print(
        f"Saved {len(scores)} classifier fits and {len(results)} paired summaries in {out}"
    )


def run(args, packages):
    # All optional imports stay out of the preview. Set CPU limits for this process only.
    for key in (
        "LOKY_MAX_CPU_COUNT",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    global np, pd, torch, TVAE, xgb, shared, boost, compute_sample_weight
    global make_generator, make_model, derive_seed, stratified_fraction_subset
    global _positive_probabilities, _score_metrics, PreprocessConfig, FoldPreprocessor, file_sha256
    # We import PyTorch first to avoid DLL initialization
    # conflicts with other libraries on Windows
    import torch
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    from ctgan import TVAE
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.utils.class_weight import compute_sample_weight
    import run_hyperparameter_sensitivity as shared
    import run_xgboost as boost
    from synthrep.config import PreprocessConfig
    from synthrep.data import load_dataset, file_sha256
    from synthrep.experiment import (
        _positive_probabilities,
        _score_metrics,
        derive_seed,
        development_holdout_split,
        stratified_fraction_subset,
    )
    from synthrep.preprocessing import FoldPreprocessor
    from synthrep.registry import make_generator, make_model

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bundle = load_dataset(DATASET, args.data_dir)
    if set(bundle.X.columns) != set(DISCRETE + CONTINUOUS):
        raise SystemExit("Expected the original ten Give Me Some Credit predictors.")
    initialize(args, packages, bundle)
    X, X_hold, y, y_hold = development_holdout_split(
        bundle, holdout_size=0.2, random_state=SEED
    )
    del X_hold, y_hold
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=1, random_state=SEED)
    cells = []
    for split, (train, valid) in enumerate(cv.split(X, y)):
        for q in FRACTIONS:
            path = (
                args.out_dir
                / "checkpoints"
                / f"split_{split:02}_pct_{round(100*q):03}.json"
            )
            print(f"Fold {split+1}/{FOLDS}, training fraction {q:.0%}", flush=True)
            if args.resume and path.is_file():
                cell = json.loads(path.read_text(encoding="utf-8"))
                validate(cell, split, q)
                print("  Reused completed checkpoint.")
            else:
                cell = fit_cell(bundle, X, y, train, valid, split, q)
                validate(cell, split, q)
                atomic_json(path, cell)
            cells.append(cell)
            print(
                f"  Time for this fold and fraction: {cell['seconds']:.1f} s",
                flush=True,
            )
            if args.pilot:
                print(
                    "Timing pilot saved. Use --run --resume to finish all remaining fits."
                )
                return
    summarize(cells, args.out_dir)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "results" / "revision_tvae"
    )
    parser.add_argument("--run", action="store_true", help="Explicitly enable fitting.")
    parser.add_argument(
        "--pilot", action="store_true", help="Stop after the first full-budget fold."
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse completed fold/budget checkpoints."
    )
    args = parser.parse_args()
    if (args.pilot or args.resume) and not args.run:
        parser.error("--pilot and --resume require --run.")
    packages, missing = preview(args.out_dir)
    if not args.run:
        print(
            "Preview only. No project data loaded, packages installed or models fitted."
        )
        return
    if missing or not all(packages.values()):
        raise SystemExit("Check the missing items above before running.")
    if packages["ctgan"] != "0.11.1":
        raise SystemExit(
            "Use ctgan==0.11.1 in the TVAE environment to reproduce this protocol."
        )
    run(args, packages)


if __name__ == "__main__":
    main()
