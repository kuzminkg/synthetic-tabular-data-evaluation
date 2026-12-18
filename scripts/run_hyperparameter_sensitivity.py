"""Sensitivity of the copula replacement effect to C and minimum leaf size"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import t
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "synthrep"
sys.path.insert(0, str(ROOT / "src"))

from synthrep.config import PreprocessConfig
from synthrep.data import DEFAULT_FILENAMES, file_sha256, load_dataset
from synthrep.experiment import (
    _positive_probabilities,
    _score_metrics,
    derive_seed,
    development_holdout_split,
)
from synthrep.preprocessing import FoldPreprocessor
from synthrep.registry import make_generator, make_model
from synthrep.stats import corrected_stderr

DATASETS = ("give_me_credit", "default_credit", "adult", "htru2")
SEED, FOLDS, REPEATS = 42, 5, 10
REGIMES = ("Real-only", "Synthetic-only")
METRICS = ("AUPRC", "AUROC")
# Each row specifies one classifier setting. All other options come from models.py.
SETTINGS = {
    "LR_C0.1": ("logreg", "C", 0.1),
    "LR_C1": ("logreg", "C", 1.0),
    "LR_C10": ("logreg", "C", 10.0),
    "RF_L1": ("random_forest", "min_samples_leaf", 1),
    "RF_L2": ("random_forest", "min_samples_leaf", 2),
    "RF_L10": ("random_forest", "min_samples_leaf", 10),
}
REFERENCE = {"logreg": "LR_C1", "random_forest": "RF_L2"}


def fingerprint(X, y):
    """Include the row order and labels when checking that inputs are identical."""
    h = hashlib.sha256(np.ascontiguousarray(X, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(y, dtype="<i8").tobytes())
    return h.hexdigest()


def prepare_split(bundle, X, y, train, valid, split):
    """Fit the preprocessor and copula once, before looping over classifiers."""
    name = bundle.name
    prep = FoldPreprocessor(
        categorical_columns=bundle.categorical_columns,
        numeric_columns=bundle.numeric_columns,
        config=replace(
            PreprocessConfig(),
            random_state=derive_seed(SEED, name, "preprocess", split),
        ),
    )
    # The full training fraction uses every real row of this outer training fold.
    y_train = y.iloc[train].reset_index(drop=True)
    X_train = prep.fit_transform(X.iloc[train], y_train)
    X_valid = prep.transform(X.iloc[valid])
    y_valid = y.iloc[valid].reset_index(drop=True)

    # Match the revised main run: classifier identity never enters the draw.
    seed = derive_seed(SEED, name, "shared", "copula", split)
    generator, _ = make_generator("copula", random_state=seed)
    sample = generator.fit(X_train, y_train).sample(len(y_train))
    if not np.array_equal(np.bincount(y_train), np.bincount(sample.y)):
        raise ValueError("Replacement changed the training class counts.")
    training = {"Real-only": (X_train, y_train), "Synthetic-only": (sample.X, sample.y)}
    return training, X_valid, y_valid, seed


def score_split(bundle, X, y, train, valid, split):
    training, Xv, yv, gen_seed = prepare_split(bundle, X, y, train, valid, split)
    hashes = {regime: fingerprint(*data) for regime, data in training.items()}
    rows = []
    for setting, (model, parameter, value) in SETTINGS.items():
        # The seed stays fixed when the regime or the hyperparameter changes.
        seed = derive_seed(SEED, bundle.name, model, "model", split)
        for regime, (Xt, yt) in training.items():
            clf = make_model(model, random_state=seed).set_params(**{parameter: value})
            if model == "random_forest":
                clf.set_params(n_estimators=300)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                clf.fit(Xt, yt)
            for warning in caught:
                print(
                    f"Warning: {bundle.name} split {split} {setting} {regime}: "
                    f"{warning.message}",
                    flush=True,
                )
            if model == "random_forest":
                # Keep parallel fitting, then sum the tree predictions in a fixed order.
                clf.set_params(n_jobs=1)
            prob = _positive_probabilities(clf, Xv, 1)
            if fingerprint(Xt, yt) != hashes[regime]:
                raise RuntimeError(
                    f"Training data changed during {setting} / {regime}."
                )
            for metric, score in _score_metrics(yv, prob).items():
                rows.append(
                    dict(
                        dataset=bundle.name,
                        split_id=split,
                        repeat_id=split // FOLDS,
                        fold_id=split % FOLDS,
                        training_fraction=1.0,
                        generator="copula_quantile",
                        setting=setting,
                        model=model,
                        parameter=parameter,
                        value=value,
                        regime=regime,
                        metric=metric,
                        score=score,
                        n_train_real=len(train),
                        n_validation=len(valid),
                        training_sha256=hashes[regime],
                        generator_seed=gen_seed,
                        model_seed=seed,
                        convergence_warning=any(
                            issubclass(w.category, ConvergenceWarning) for w in caught
                        ),
                    )
                )
            del clf
    return pd.DataFrame(rows)


def validate(frame, dataset, split, n_train, n_valid):
    expected = {(s, r, m) for s in SETTINGS for r in REGIMES for m in METRICS}
    observed = set(zip(frame.setting, frame.regime, frame.metric))
    if (
        observed != expected
        or len(frame) != len(expected)
        or not frame.dataset.eq(dataset).all()
        or not frame.split_id.eq(split).all()
        or not frame.n_train_real.eq(n_train).all()
        or not frame.n_validation.eq(n_valid).all()
        or not frame.score.between(0, 1).all()
        or not frame.groupby("regime").training_sha256.nunique().eq(1).all()
    ):
        raise ValueError(f"Incomplete or inconsistent scores: {dataset}, split {split}")


def interval(values, n_train, n_valid):
    """Apply the same paired, corrected-resampling formula as Section 2.6."""
    se = corrected_stderr(values, n_train=n_train, n_test=n_valid)
    half = t.ppf(0.975, len(values) - 1) * se
    return dict(
        mean_delta=values.mean(),
        sd_delta=values.std(ddof=1),
        corrected_se=se,
        ci_low=values.mean() - half,
        ci_high=values.mean() + half,
    )


def save_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def summarize(scores, out):
    effects, changes = [], []
    for (dataset, metric), group in scores.groupby(["dataset", "metric"]):
        wide = group.pivot(
            index="split_id", columns=["setting", "regime"], values="score"
        )
        if len(wide) != FOLDS * REPEATS or wide.isna().any().any():
            raise ValueError(f"Missing pairs: {dataset}, {metric}")
        sizes = group.drop_duplicates("split_id")
        n_train, n_valid = sizes.n_train_real.mean(), sizes.n_validation.mean()
        real = wide.xs("Real-only", axis=1, level="regime")
        synth = wide.xs("Synthetic-only", axis=1, level="regime")
        delta = synth - real
        for setting, (model, parameter, value) in SETTINGS.items():
            base = dict(
                dataset=dataset,
                metric=metric,
                setting=setting,
                model=model,
                parameter=parameter,
                value=value,
                n_pairs=len(wide),
            )
            effects.append(
                dict(
                    **base,
                    mean_real=real[setting].mean(),
                    mean_synthetic=synth[setting].mean(),
                    **interval(delta[setting], n_train, n_valid),
                )
            )
            # Compare effects within each split before summarizing over splits.
            ref = REFERENCE[model]
            if setting != ref:
                difference = delta[setting] - delta[ref]
                changes.append(
                    dict(
                        **base,
                        reference_setting=ref,
                        **interval(difference, n_train, n_valid),
                    )
                )
    results = pd.DataFrame(effects)
    save_csv(scores, out / "fold_scores.csv")
    save_csv(results, out / "paired_summary.csv")
    save_csv(pd.DataFrame(changes), out / "effect_changes_vs_default.csv")
    table = results[results.metric == "AUPRC"].pivot(
        index="setting", columns="dataset", values="mean_delta"
    )
    save_csv(
        table.loc[list(SETTINGS), list(DATASETS)].reset_index(), out / "ap_effects.csv"
    )
    print(f"Saved {len(scores)} scores and {len(effects)} paired summaries in {out}")
    print(
        "Fits with convergence warnings:",
        int(scores.convergence_warning.sum()) // len(METRICS),
    )


def initialize(data, out, resume):
    # Refuse to mix runs if code, input files or software versions have changed.
    manifest = dict(
        seed=SEED,
        folds=FOLDS,
        repeats=REPEATS,
        holdout_size=0.20,
        settings=SETTINGS,
        datasets={
            name: file_sha256(data / DEFAULT_FILENAMES[name]) for name in DATASETS
        },
        script=file_sha256(__file__),
        package={p.name: file_sha256(p) for p in sorted(SRC.glob("*.py"))},
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
    )
    text = json.dumps(manifest, sort_keys=True, indent=2)
    path = out / "run_manifest.json"
    if resume:
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            raise SystemExit(
                "Cannot resume: missing manifest or changed inputs, code or versions."
            )
    else:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(
                "Output folder is not empty. Use --resume or choose a new --out-dir."
            )
        out.mkdir(exist_ok=True, parents=True)
        path.write_text(text, encoding="utf-8")
    (out / "checkpoints").mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "results" / "revision_sensitivity"
    )
    parser.add_argument(
        "--run", action="store_true", help="Start fitting. Default: preview only."
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse this script's completed splits."
    )
    args = parser.parse_args()
    if args.resume and not args.run:
        parser.error("Use --run --resume to continue a previous sensitivity run.")
    splits = FOLDS * REPEATS
    fits = len(DATASETS) * splits * len(SETTINGS) * len(REGIMES)
    print("Copula replacement, full training fraction. Seed:", SEED)
    print("Datasets:", ", ".join(DATASETS))
    print("Settings:", ", ".join(SETTINGS))
    print(f"{splits} splits per dataset, {fits:,} fits. Output: {args.out_dir}")
    if not args.run:
        print("Preview only. No data loaded or models fitted. Add --run to start.")
        return

    initialize(args.data_dir, args.out_dir, args.resume)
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
            path = args.out_dir / "checkpoints" / f"{name}_{split:02d}.csv"
            reuse = args.resume and path.is_file()
            print(
                f"{name} split {split+1}/{splits}: {'reuse' if reuse else 'fit'}",
                flush=True,
            )
            if not reuse:
                frame = score_split(bundle, X, y, train, valid, split)
                validate(frame, name, split, len(train), len(valid))
                save_csv(frame, path)
            frame = pd.read_csv(path, float_precision="round_trip")
            validate(frame, name, split, len(train), len(valid))
            parts.append(frame)
    summarize(pd.concat(parts, ignore_index=True), args.out_dir)


if __name__ == "__main__":
    main()
