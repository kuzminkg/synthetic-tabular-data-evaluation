"""Exploratory development diagnostics for the copula replacement effect.

All datasets: we compare real-only and copula-only logistic regression, using
standard preprocessing, clipping alone, and clipping with rescaling.

Give Me Some Credit: we repeat with random forests and add two controls for both
classifiers.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

import run_hyperparameter_sensitivity as shared
from synthrep.data import DEFAULT_FILENAMES, file_sha256, load_dataset
from synthrep.experiment import (
    _positive_probabilities,
    _score_metrics,
    derive_seed,
    development_holdout_split,
)
from synthrep.registry import make_model

FOCUS = "give_me_credit"
DATASETS = shared.DATASETS
SEED, FOLDS, REPEATS = shared.SEED, shared.FOLDS, shared.REPEATS
SPLITS = FOLDS * REPEATS
CUTS = (0.01, 0.99)
BASE = (
    "real",
    "copula",
    "real_clip",
    "copula_clip",
    "real_clip_scaled",
    "copula_clip_scaled",
)
CONTROLS = ("restored_margins", "independent_columns")


def design(dataset):
    if dataset == FOCUS:
        return ("logreg", "random_forest"), BASE + CONTROLS
    return ("logreg",), BASE


def make_controls(real, y, synth, u, split):
    """Exact marginal matching and a separate within-class permutation control."""
    R, G = real.to_numpy(), synth.to_numpy()
    restored, shuffled = G.copy(), R.copy()
    ties = np.random.default_rng(derive_seed(SEED, FOCUS, "ties", split))
    rng = np.random.default_rng(derive_seed(SEED, FOCUS, "shuffle", "real", split))
    for k in (0, 1):
        i = np.flatnonzero(y.to_numpy() == k)
        j = np.flatnonzero(u.to_numpy() == k)
        if i.size != j.size:
            raise ValueError("Real and synthetic class sizes differ.")
        for col in range(R.shape[1]):
            # Break synthetic ties reproducibly before assigning sorted real values.
            idx = ties.permutation(j)
            order = idx[np.argsort(G[idx, col], kind="stable")]
            restored[order, col] = np.sort(R[i, col])
            shuffled[i, col] = R[rng.permutation(i), col]
        original = np.sort(R[i], axis=0)
        for test in (restored[j], shuffled[i]):
            if not np.array_equal(np.sort(test, axis=0), original):
                raise ValueError("A control changed a within-class empirical marginal.")
    return pd.DataFrame(restored, columns=real.columns), pd.DataFrame(
        shuffled, columns=real.columns
    )


def make_inputs(dataset, split, training, validation):
    real, y = training["Real-only"]
    generated, u = training["Synthetic-only"]
    lo, hi = np.quantile(real.to_numpy(), CUTS, axis=0)

    def clip(A):
        return pd.DataFrame(np.clip(A.to_numpy(), lo, hi), columns=A.columns)

    R, G, V = map(clip, (real, generated, validation))
    scale = StandardScaler().fit(R.to_numpy())

    def rescale(A):
        return pd.DataFrame(scale.transform(A.to_numpy()), columns=A.columns)

    Vs = rescale(V)
    cases = {
        "real": (real, y, validation),
        "copula": (generated, u, validation),
        "real_clip": (R, y, V),
        "copula_clip": (G, u, V),
        "real_clip_scaled": (rescale(R), y, Vs),
        "copula_clip_scaled": (rescale(G), u, Vs),
    }
    if dataset == FOCUS:
        restored, shuffled = make_controls(real, y, generated, u, split)
        cases["restored_margins"] = restored, u, validation
        cases["independent_columns"] = shuffled, y, validation
    return cases, lo, hi


def diagnostics(dataset, split, cases, lo, hi):
    # All distances refer to the original standardized feature space.
    features, dependence = [], []
    real, y, _ = cases["real"]
    for k in (0, 1):
        R = real.loc[y.eq(k)]
        pairs = np.triu_indices(R.shape[1], k=1)
        cov = R.cov().to_numpy()[pairs]
        corr = R.corr(method="spearman").to_numpy()[pairs]
        base = dict(dataset=dataset, split_id=split, label=k)
        for case in ("copula", *CONTROLS):
            if case not in cases:
                continue
            A, w, _ = cases[case]
            G = A.loc[w.eq(k)]
            d_cov = G.cov().to_numpy()[pairs] - cov
            d_corr = G.corr(method="spearman").to_numpy()[pairs] - corr
            good = np.isfinite(d_corr)
            # Rank correlations with constant columns are undefined, not zero.
            dependence.append(
                dict(
                    **base,
                    case=case,
                    covariance_rms=float(np.sqrt(np.mean(d_cov**2))),
                    spearman_mean_abs=(
                        float(np.mean(abs(d_corr[good]))) if good.any() else None
                    ),
                    valid_pairs=int(good.sum()),
                    total_pairs=int(good.size),
                )
            )
            if case == "copula":
                for j, col in enumerate(R.columns):
                    a, b = np.sort(R[col].to_numpy()), np.sort(G[col].to_numpy())
                    features.append(
                        dict(
                            **base,
                            feature=str(col),
                            real_sd=float(a.std()),
                            copula_sd=float(b.std()),
                            mean_abs_quantile_gap=float(np.mean(abs(a - b))),
                            real_outside=float(np.mean((a < lo[j]) | (a > hi[j]))),
                            copula_outside=float(np.mean((b < lo[j]) | (b > hi[j]))),
                        )
                    )
    return features, dependence


def fit_split(bundle, X, y, train, valid, split):
    start = time.perf_counter()
    d = bundle.name
    training, V, z, gen_seed = shared.prepare_split(bundle, X, y, train, valid, split)
    cases, lo, hi = make_inputs(d, split, training, V)
    features, dependence = diagnostics(d, split, cases, lo, hi)
    rows = []
    for case, (A, w, B) in cases.items():
        digest = shared.fingerprint(A, w)
        for model in design(d)[0]:
            seed = derive_seed(SEED, d, model, "model", split)
            clf = make_model(model, random_state=seed)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                clf.fit(A, w)
            for warning in caught:
                print(f"  {case} {model}: {warning.message}", flush=True)
            if model == "random_forest":
                clf.set_params(n_jobs=1)
            p = _positive_probabilities(clf, B, 1)
            if shared.fingerprint(A, w) != digest:
                raise RuntimeError("Classifier modified its training data.")
            metrics = _score_metrics(z, p)
            rows.append(
                dict(
                    dataset=d,
                    split_id=split,
                    model=model,
                    case=case,
                    AP=float(metrics["AUPRC"]),
                    AUROC=float(metrics["AUROC"]),
                    n_train_real=len(train),
                    n_validation=len(valid),
                    model_seed=seed,
                    generator_seed=gen_seed,
                    training_sha256=digest,
                    convergence_warning=any(
                        issubclass(c.category, ConvergenceWarning) for c in caught
                    ),
                )
            )
            del clf
    return dict(
        scores=rows,
        features=features,
        dependence=dependence,
        seconds=time.perf_counter() - start,
    )


def validate(cell, dataset, split, n_train, n_validation):
    models, cases = design(dataset)
    expected = {(m, c) for m in models for c in cases}
    rows = cell["scores"]
    if (
        len(rows) != len(expected)
        or {(r["model"], r["case"]) for r in rows} != expected
        or any(
            r["dataset"] != dataset
            or r["split_id"] != split
            or r["n_train_real"] != n_train
            or r["n_validation"] != n_validation
            for r in rows
        )
        or any(not 0 <= r[k] <= 1 for r in rows for k in ("AP", "AUROC"))
        or len(cell["dependence"]) != (6 if dataset == FOCUS else 2)
    ):
        raise ValueError(f"Invalid or incomplete checkpoint: {dataset}, split {split}")
    for c in cases:
        if len({r["training_sha256"] for r in rows if r["case"] == c}) != 1:
            raise ValueError("Training samples differ between classifiers.")


def contrasts(w):
    base = w.copula - w.real
    clipped = w.copula_clip - w.real_clip
    scaled = w.copula_clip_scaled - w.real_clip_scaled
    effects = {
        "copula_minus_real": base,
        "copula_minus_real_after_clip": clipped,
        "copula_minus_real_after_clip_and_rescale": scaled,
        "effect_change_clipping_only": clipped - base,
        "effect_change_rescaling_after_clip": scaled - clipped,
        "effect_change_clip_and_rescale": scaled - base,
        "real_clip_scaled_minus_real": w.real_clip_scaled - w.real,
        "copula_clip_scaled_minus_copula": w.copula_clip_scaled - w.copula,
    }
    if "restored_margins" in w:
        effects.update(
            restored_minus_real=w.restored_margins - w.real,
            restored_minus_copula=w.restored_margins - w.copula,
            independent_columns_minus_real=w.independent_columns - w.real,
            restored_minus_independent=w.restored_margins - w.independent_columns,
        )
    return pd.DataFrame(effects)


def summarize(cells, out):
    scores = pd.DataFrame([row for cell in cells for row in cell["scores"]])
    results = []
    for dataset, group in scores.groupby("dataset"):
        n, v = group.n_train_real.mean(), group.n_validation.mean()
        for metric in ("AP", "AUROC"):
            by_model = {}
            for model, g in group.groupby("model"):
                w = g.pivot(index="split_id", columns="case", values=metric)
                if len(w) != SPLITS or w.isna().any().any():
                    raise ValueError("Missing split scores.")
                by_model[model] = contrasts(w)
            if dataset == FOCUS:
                # Compute classifier contrasts on matched splits, before averaging.
                by_model["LR_minus_RF"] = by_model["logreg"] - by_model["random_forest"]
            for model, frame in by_model.items():
                for contrast, delta in frame.items():
                    results.append(
                        dict(
                            dataset=dataset,
                            metric=metric,
                            model=model,
                            contrast=contrast,
                            n_pairs=len(delta),
                            n_positive=int((delta > 0).sum()),
                            n_negative=int((delta < 0).sum()),
                            **shared.interval(delta, n, v),
                        )
                    )
    means = scores.groupby(["dataset", "model", "case"], as_index=False)[
        ["AP", "AUROC"]
    ].mean()
    shared.save_csv(scores, out / "fold_scores.csv")
    shared.save_csv(means, out / "mean_scores.csv")
    shared.save_csv(pd.DataFrame(results), out / "paired_effects.csv")
    for key in ("features", "dependence"):
        shared.save_csv(
            pd.DataFrame([r for cell in cells for r in cell[key]]), out / f"{key}.csv"
        )
    print(
        "Total fits:",
        len(scores),
        "| convergence warnings:",
        int(scores.convergence_warning.sum()),
    )
    print("Saved scores, contrasts and distribution diagnostics in", out)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def initialize(args):
    data, out = args.data_dir, args.out_dir
    manifest = dict(
        training_fraction=1.0,
        holdout_size=0.2,
        splits=SPLITS,
        seed=SEED,
        cuts=list(CUTS),
        script=file_sha256(__file__),
        shared=file_sha256(shared.__file__),
        package={p.name: file_sha256(p) for p in sorted(shared.SRC.glob("*.py"))},
        datasets={d: file_sha256(data / DEFAULT_FILENAMES[d]) for d in DATASETS},
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=shared.sklearn.__version__,
        scipy=shared.scipy.__version__,
    )
    path = out / "run_manifest.json"
    if args.resume:
        if (
            not path.is_file()
            or json.loads(path.read_text(encoding="utf-8")) != manifest
        ):
            raise SystemExit(
                "Cannot resume: missing manifest or different inputs, code or versions."
            )
    else:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(
                "Folder is not empty. Use --run --resume or a new --out-dir."
            )
        out.mkdir(parents=True, exist_ok=True)
        write_json(path, manifest)
    (out / "checkpoints").mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=shared.ROOT / "data")
    parser.add_argument(
        "--out-dir", type=Path, default=shared.ROOT / "results" / "revision_mechanism"
    )
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if (args.pilot or args.resume) and not args.run:
        parser.error("--pilot and --resume require --run")
    print("Copula replacement | Full training fraction | Development only")
    print("Logistic regression: four datasets. Random forest: Give Me Some Credit.")
    print("Clipping at 1% and 99%, with and without rescaling.")
    print("Give Me Some Credit also tests matched margins and within-class shuffling.")
    count = sum(len(design(d)[0]) * len(design(d)[1]) for d in DATASETS) * SPLITS
    print(f"{SPLITS} splits per dataset, {count:,} fits. Output: {args.out_dir}")
    if not args.run:
        print("Preview only. No project data loaded or models fitted.")
        return
    initialize(args)
    cells = []
    for name in DATASETS:
        b = load_dataset(name, args.data_dir)
        X, Xhold, y, yhold = development_holdout_split(
            b, holdout_size=0.20, random_state=SEED
        )
        del Xhold, yhold
        X, y = X.reset_index(drop=True), y.reset_index(drop=True)
        cv = RepeatedStratifiedKFold(
            n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED
        )
        for split, (train, valid) in enumerate(cv.split(X, y)):
            path = args.out_dir / "checkpoints" / f"{name}_{split:02}.json"
            print(f"{name} {split+1}/{SPLITS}", flush=True)
            if args.resume and path.is_file():
                cell = json.loads(path.read_text(encoding="utf-8"))
                print("  Reusing checkpoint.", flush=True)
            else:
                cell = fit_split(b, X, y, train, valid, split)
                validate(cell, name, split, len(train), len(valid))
                write_json(path, cell)
            validate(cell, name, split, len(train), len(valid))
            cells.append(cell)
            print(f"  {cell['seconds']:.1f} seconds", flush=True)
            if args.pilot:
                print("Pilot complete. Use --run --resume to finish.")
                return
    summarize(cells, args.out_dir)


if __name__ == "__main__":
    main()
