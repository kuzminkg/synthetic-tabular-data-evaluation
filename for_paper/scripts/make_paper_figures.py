from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, FuncFormatter
    import numpy as np
    import pandas as pd
    import scipy
    from scipy.stats import t
    import seaborn as sns
except ModuleNotFoundError as error:
    raise SystemExit(
        f"Missing plotting dependency: {error.name}. "
        "Install the missing package in your plotting environment."
    ) from error

# Resolve default paths from the script so it can also be called from another folder.
HOME = Path(__file__).resolve().parents[1]
PAPER = HOME if HOME.name == "for_paper" else HOME / "for_paper"
RESULTS = PAPER.parent / "results"
DS = {
    "give_me_credit": "Give Me Some Credit",
    "default_credit": "Default Credit",
    "adult": "Adult",
    "htru2": "HTRU2",
}
CATS = ["adult", "default_credit"]
MODELS = {"logreg": "Logistic regression", "random_forest": "Random forest"}
COP = "copula_quantile"
GEN = {"bootstrap": "Bootstrap", "smote": "Interpolation", COP: "Gaussian copula"}
METRICS = {"AUPRC": "Average precision", "AUROC": "AUROC"}
BASE, SYN, ONE, THREE = "Real-only", "Synthetic-only", "Mixed +1x", "Mixed +3x"
REGIMES = [SYN, ONE, THREE]
FRACTIONS = [0.10, 0.25, 0.50, 1.0]
KEY = ["dataset", "model", "generator", "training_fraction", "metric"]
SIG = "significant_holm_0.05"
ENC = ["Ordinal, real", "Ordinal, mixed +1×", "Target order, real", "One-hot, real"]
INK, LIGHT = "#172C40", "#DBE3E8"
BLUE, ORANGE, GREEN, PURPLE, SLATE = (
    "#006DAD",
    "#C34A0A",
    "#00785E",
    "#77469E",
    "#43576A",
)
STYLE = {
    BASE: (SLATE, "D", "-"),
    SYN: (BLUE, "o", "-"),
    ONE: (GREEN, "s", (0, (4, 2))),
    THREE: (PURPLE, "^", (0, (1.6, 1.5))),
}
CREDIT = "give_me_credit"
CLASSIFIERS = {
    "logreg": (MODELS["logreg"], ORANGE, "o"),
    "random_forest": (MODELS["random_forest"], BLUE, "s"),
    "xgboost": ("XGBoost", GREEN, "^"),
}
COMPARISON = ["panel", "dataset", "training_fraction", "generator", "model"]
PAIR = [*COMPARISON, "split_id", "n_train_real", "n_validation"]
RED = "#B9430C"
STEPS = ["Standard", "Clipped", "Clipped and\nrescaled"]
CASES = ["", "_clip", "_clip_scaled"]
CONTRASTS = [
    "copula_minus_real",
    "copula_minus_real_after_clip",
    "copula_minus_real_after_clip_and_rescale",
]


def require(test, message):
    if not test:
        raise ValueError(message)


def load(path):
    return pd.read_csv(path, float_precision="round_trip")


def detect_main():
    """Prefer the designated main run. Require an explicit choice if alternatives tie."""
    preferred = RESULTS / "revision_main" / "fold_scores.csv"
    if preferred.is_file():
        return preferred.parent  # The caller will validate the policy and every split.
    found = []
    for path in sorted(RESULTS.rglob("fold_scores.csv")):
        try:
            frame = pd.read_csv(
                path,
                usecols=["categorical_encoding", "regularization_policy", "status"],
            )
        except ValueError:
            continue  # Secondary experiments have different column names.
        if (
            len(frame) == 38400
            and frame.categorical_encoding.eq("target_order").all()
            and frame.regularization_policy.eq("fixed").all()
            and frame.status.eq("ok").all()
        ):
            found.append(path.parent)
    if len(found) != 1:
        candidates = "\n".join(map(str, found))
        raise ValueError(
            f"Found {len(found)} possible main runs under {RESULTS}.\n{candidates}\n"
            "Specify --main-dir followed by your completed fixed-C results folder."
        )
    return found[0]


def validate_folds(f, encoding):
    """Reject incomplete, duplicated, mislabelled or adjusted-C comparisons."""
    main, onehot = encoding == "target_order", encoding == "onehot"
    levels = [
        list(DS) if main else CATS,
        list(MODELS) if main else ["logreg"],
        ["none"] if onehot else list(GEN),
        FRACTIONS if main else [0.5, 1.0],
        list(METRICS),
        [BASE] if onehot else [BASE, *REGIMES],
        range(50),
    ]
    idx = KEY + ["regime", "split_id"]
    expected = pd.MultiIndex.from_product(levels, names=idx)
    actual = pd.MultiIndex.from_frame(f[idx])
    require(
        actual.is_unique
        and len(actual) == len(expected)
        and expected.isin(actual).all(),
        f"{encoding}: unexpected, missing or duplicate fold scores",
    )
    require(
        (
            f.status.eq("ok")
            & f.score.between(0, 1)
            & f.categorical_encoding.eq(encoding)
            & f.regularization_policy.eq("fixed")
            & f.n_train_real.gt(0)
            & f.n_validation.gt(0)
            & f.fold_id.between(0, 4)
            & f.split_id.eq(5 * f.repeat_id + f.fold_id)
        ).all(),
        f"{encoding}: check score status, training policy or split identifiers",
    )
    require(
        f.loc[f.model.eq("logreg"), "logreg_c"].eq(1.0).all(), "Expected fixed C = 1"
    )
    if not onehot:
        require(
            f.synthetic_mode.eq("class_conditional").all(), "Unexpected generation mode"
        )
    if main:
        repeats = (
            f.loc[f.regime.eq(BASE)]
            .groupby(["dataset", "model", "training_fraction", "metric", "split_id"])
            .score.nunique()
        )
        require(
            repeats.eq(1).all(),
            "Real-only scores differ across generators. Check the run folder.",
        )


def verify_paired(f, p, encoding):
    """Validate entire families before filtering for figures. CIs refer to paired differences."""
    size = 72 if encoding == "target_order" else 36
    id_ = KEY + ["candidate_regime"]
    require(
        not p.duplicated(id_).any()
        and len(p) == 3 * (len(f) // 200)
        and p.reference_regime.eq(BASE).all()
        and p.n_pairs.eq(50).all()
        and p.categorical_encoding.eq(encoding).all()
        and p.alternative.eq("two-sided").all()
        and p.holm_family_size.eq(size).all(),
        f"{encoding}: invalid comparison grid",
    )
    wide = f.pivot(
        index=KEY + ["split_id"], columns="regime", values="score"
    ).sort_index()
    n = f[KEY + ["split_id", "n_validation", "n_train_real"]].drop_duplicates()
    require(len(n) == len(wide), f"{encoding}: inconsistent fold sizes")
    sizes = n.groupby(KEY)[["n_validation", "n_train_real"]].mean()
    parts = []
    for regime in REGIMES:
        d = wide[regime] - wide[BASE]
        group = d.groupby(level=KEY)
        means = wide[[BASE, regime]].groupby(level=KEY).mean()
        tab = sizes.assign(
            candidate_regime=regime,
            mean_reference=means[BASE],
            mean_candidate=means[regime],
            mean_delta=group.mean(),
            sd_delta=group.std(),
        )
        tab["corrected_se"] = tab.sd_delta * np.sqrt(
            1 / 50 + tab.n_validation / tab.n_train_real
        )
        h = t.ppf(0.975, 49) * tab.corrected_se
        tab["ci_low"], tab["ci_high"] = tab.mean_delta - h, tab.mean_delta + h
        ratio = tab.mean_delta.abs().div(tab.corrected_se).fillna(0.0)
        tab["p_value"] = 2 * t.sf(ratio, 49)
        parts.append(tab.reset_index())
    calc = pd.concat(parts, ignore_index=True)

    def holm(series):
        require(len(series) == size, "Incomplete Holm family")
        ordered = series.sort_values(kind="stable")
        return (
            (ordered * np.arange(size, 0, -1))
            .cummax()
            .clip(upper=1)
            .reindex(series.index)
        )

    calc["p_value_holm"] = calc.groupby(["dataset", "model"]).p_value.transform(holm)
    calc[SIG] = calc.p_value_holm.lt(0.05)
    paired = p.set_index(id_).sort_index()
    check = calc.set_index(id_).sort_index()
    require(check.index.equals(paired.index), f"{encoding}: mismatched comparison keys")
    for k in (
        "n_validation",
        "n_train_real",
        "mean_reference",
        "mean_candidate",
        "mean_delta",
        "corrected_se",
        "ci_low",
        "ci_high",
        "p_value",
        "p_value_holm",
    ):
        np.testing.assert_allclose(
            check[k], paired[k], atol=2e-12, rtol=2e-9, err_msg=f"{encoding}: {k}"
        )
    require(
        np.array_equal(check[SIG], paired[SIG]), "Inconsistent Holm significance flags"
    )
    print(f"Verified {len(p):,} {encoding} comparisons against {len(f):,} scores.")


def absolute_scores(f, c):
    """Figure 4 displays descriptive percentiles of scores across the 50 splits."""
    s = f[f.generator.eq(COP) & f.metric.eq("AUPRC") & f.regime.isin([BASE, SYN])]
    d = s.groupby(
        ["dataset", "model", "training_fraction", "regime"], as_index=False
    ).score.agg(
        mean_AP="mean",
        split_p05=lambda x: x.quantile(0.05, interpolation="linear"),
        split_p95=lambda x: x.quantile(0.95, interpolation="linear"),
        n_splits="size",
    )
    refs = c[c.candidate_regime.eq(SYN)].set_index(
        ["dataset", "model", "training_fraction"]
    )
    for regime, col in [(BASE, "mean_reference"), (SYN, "mean_candidate")]:
        means = d[d.regime.eq(regime)].set_index(refs.index.names).mean_AP
        np.testing.assert_allclose(
            means.loc[refs.index], refs[col], atol=1e-12, rtol=1e-10
        )
    return d


def encoding_scores(f, ordinal, onehot):
    """Check that the separate benchmarks used matching validation fold sizes."""
    chunks = []
    split_key = ["dataset", "metric", "split_id"]
    for label, (scores, regime) in zip(
        ENC, [(ordinal, BASE), (ordinal, ONE), (f, BASE), (onehot, BASE)]
    ):
        rows = scores[
            scores.dataset.isin(CATS)
            & scores.model.eq("logreg")
            & scores.training_fraction.eq(1)
            & scores.regime.eq(regime)
            & scores.generator.isin([COP, "none"])
        ]
        require(
            len(rows) == 200 and not rows.duplicated(split_key).any(),
            "Incomplete encoding benchmark",
        )
        sizes = rows.set_index(split_key)[
            ["n_train_real", "n_validation", "positive_rate_validation"]
        ].sort_index()
        if not chunks:
            reference = sizes
        else:
            np.testing.assert_allclose(sizes, reference, atol=1e-12, rtol=1e-10)
        part = rows.groupby(["dataset", "metric"], as_index=False).score.agg(
            score="mean", n_splits="size"
        )
        chunks.append(part.assign(pipeline=label))
    return pd.concat(chunks, ignore_index=True)


def make_pairs(frame, panel, generator, candidate):
    """Match on the actual split and fold sizes, never on row order."""
    frame = frame.assign(panel=panel, generator=generator)
    pairs = frame.pivot(index=PAIR, columns="regime", values="score")
    pairs = pairs[["Real-only", candidate]].rename(
        columns={"Real-only": "AP_real", candidate: "AP_synthetic"}
    )
    return pairs.reset_index().rename_axis(columns=None)


def classifier_pairs(main, xgb, tvae):
    """Panel a uses the full grid. Both panel b comparisons use their own five-fold run."""
    require(
        len(xgb) == 800 and xgb.model.eq("xgboost").all(), "Incomplete XGBoost run."
    )
    require(len(tvae) == 90 and tvae.dataset.eq(CREDIT).all(), "Incomplete TVAE run.")
    require(
        set(tvae.regime) == {BASE, "Copula-only", "TVAE-only"},
        "Unexpected TVAE regimes.",
    )
    hashes = tvae.groupby(["training_fraction", "split_id", "regime"]).training_sha256
    require(
        tvae.training_sha256.notna().all() and hashes.nunique().eq(1).all(),
        "TVAE comparison uses different samples by classifier.",
    )
    fields = [
        "dataset",
        "training_fraction",
        "model",
        "split_id",
        "n_train_real",
        "n_validation",
        "regime",
        "score",
    ]
    # Panel a gives 4 datasets x 3 classifiers x 50 splits = 600 pairs.
    # AUPRC is the name used for noninterpolated AP in the main and XGBoost runs.
    selection = "training_fraction == 1 and metric == 'AUPRC' and generator == 'copula_quantile'"
    copula = pd.concat(
        [df.query(selection)[fields] for df in (main, xgb)], ignore_index=True
    )
    # Panel b gives 2 budgets x 2 generators x 3 classifiers x 5 folds = 60 pairs.
    # Its copula and real baselines come from this same five-fold comparison.
    small = tvae.rename(columns={"n_train": "n_train_real", "AP": "score"})
    return pd.concat(
        [
            make_pairs(copula, "a", "Copula", SYN),
            make_pairs(small, "b", "Copula", "Copula-only"),
            make_pairs(small, "b", "TVAE", "TVAE-only"),
        ],
        ignore_index=True,
    )


def comparison_summary(df):
    """Apply the corrected paired interval to the 50-split comparison only."""
    expected = {("a", d, 1.0, "Copula", m): 50 for d in DS for m in CLASSIFIERS}
    expected.update(
        {
            ("b", CREDIT, q, g, m): 5
            for q in (0.1, 1.0)
            for g in ("Copula", "TVAE")
            for m in CLASSIFIERS
        }
    )
    if df.groupby(COMPARISON).size().to_dict() != expected or len(df) != sum(
        expected.values()
    ):
        raise ValueError("Incomplete, duplicate or unexpected paired scores.")
    if not (
        df.AP_real.between(0, 1)
        & df.AP_synthetic.between(0, 1)
        & df.n_train_real.gt(0)
        & df.n_validation.gt(0)
    ).all():
        raise ValueError("Invalid fold scores or sample sizes.")
    counts = df.groupby(["panel", "dataset", "training_fraction", "split_id"])[
        ["n_train_real", "n_validation"]
    ].nunique()
    require(counts.eq(1).all().all(), "Classifiers disagree on the size of a split.")
    result = []
    for key, group in df.groupby(COMPARISON):
        n = expected[key]
        if sorted(group.split_id) != list(range(n)):
            raise ValueError(f"Unexpected split IDs in {key}")
        # Subtract the matched real score for each split before averaging.
        diff = group.AP_synthetic - group.AP_real
        mean = diff.mean()
        if key[0] == "a":
            rho = group.n_validation.mean() / group.n_train_real.mean()
            half = t.ppf(0.975, n - 1) * diff.std(ddof=1) * np.sqrt(1 / n + rho)
            low, high = mean - half, mean + half
        else:
            low, high = diff.min(), diff.max()
        kind = "corrected_95pct_CI" if key[0] == "a" else "observed_range"
        result.append([*key, n, mean, low, high, kind])
    columns = [*COMPARISON, "n", "mean_delta", "low", "high", "interval_type"]
    return pd.DataFrame(result, columns=columns)


def verify_comparison(s, main_tests, xgb, tvae):
    """Check all plotted values against the three saved summary tables."""
    a = main_tests.query(
        "generator == 'copula_quantile' and candidate_regime == 'Synthetic-only' "
        "and metric == 'AUPRC' and training_fraction == 1"
    )
    x = load(xgb / "paired_summary.csv").query("metric == 'AUPRC'")
    b = load(tvae / "paired_summary.csv").query("metric == 'AP'").copy()
    b["generator"] = b.candidate.str.replace("-only", "", regex=False)
    a = pd.concat([a, x], ignore_index=True).assign(
        panel="a", training_fraction=1.0, generator="Copula"
    )
    b = b.assign(panel="b", dataset=CREDIT)
    cols = [*COMPARISON, "mean_delta", "low", "high"]
    saved = pd.concat(
        [
            a.rename(columns={"ci_low": "low", "ci_high": "high"})[cols],
            b.rename(columns={"min_delta": "low", "max_delta": "high"})[cols],
        ]
    )
    check = s.set_index(COMPARISON).sort_index()
    saved = saved.set_index(COMPARISON).sort_index()
    if not saved.index.equals(check.index):
        raise ValueError("The saved tables differ from the expected comparisons.")
    np.testing.assert_allclose(
        check[list(saved.columns)], saved, atol=1e-12, rtol=1e-10
    )


def preprocessing_scores(folder, main):
    """Check the three paired effects and match the unmodified case to the main run."""
    data = load(folder / "fold_scores.csv")
    table = load(folder / "paired_effects.csv")
    mask = "dataset == 'give_me_credit' and model == 'logreg'"
    obs = data.query(mask)
    recorded = (
        table.query(mask + " and metric == 'AP'").set_index("contrast").loc[CONTRASTS]
    )
    wide = obs.pivot(index="split_id", columns="case", values="AP").sort_index()
    if wide.index.tolist() != list(range(50)) or obs.convergence_warning.any():
        raise ValueError("Expected 50 development splits without convergence warnings.")
    counts = obs[["split_id", "n_validation", "n_train_real"]].drop_duplicates()
    if (
        len(counts) != 50
        or not counts.n_train_real.eq(96000).all()
        or not counts.n_validation.eq(24000).all()
    ):
        raise ValueError(
            "Unexpected split sizes. Use the full-budget mechanism results."
        )
    columns = [source + suffix for source in ("real", "copula") for suffix in CASES]
    scores = (
        wide[columns].reset_index().merge(counts, on="split_id", validate="one_to_one")
    )
    real, syn, _, means, radius = preprocessing_effects(scores)
    if not all(
        np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1 for a in (real, syn)
    ):
        raise ValueError("Missing or invalid average precision scores.")
    expected = np.column_stack((means, means - radius, means + radius))
    np.testing.assert_allclose(
        recorded[["mean_delta", "ci_low", "ci_high"]].to_numpy(),
        expected,
        atol=1e-12,
        rtol=1e-10,
    )
    baseline = main.query(
        mask + " and metric == 'AUPRC' and training_fraction == 1"
        " and generator == 'copula_quantile'"
    )
    original = baseline.pivot(index="split_id", columns="regime", values="score")
    np.testing.assert_allclose(
        wide[["real", "copula"]], original[[BASE, SYN]], atol=1e-12, rtol=1e-10
    )
    return scores.rename_axis(columns=None)


def preprocessing_effects(scores):
    """Measure all three changes within split, then allow for overlapping folds."""
    real, syn = (
        scores[[src + suffix for suffix in CASES]].to_numpy()
        for src in ("real", "copula")
    )
    n = len(scores)
    delta = syn - real
    rho = scores.n_validation.mean() / scores.n_train_real.mean()
    radius = t.ppf(0.975, n - 1) * delta.std(axis=0, ddof=1) * np.sqrt(1 / n + rho)
    return real, syn, delta, delta.mean(axis=0), radius


# Shared typography. Tighter panels use slightly smaller labels.
def configure(xtick=9, ytick=9, legend=9.6, axis=9.5, ypad=4):
    sns.set_theme(
        context="paper",
        style="whitegrid",
        font="DejaVu Sans",
        palette="colorblind",
        rc={
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": xtick,
            "ytick.labelsize": ytick,
            "legend.fontsize": legend,
            "axes.labelsize": axis,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#92A2AD",
            "grid.linewidth": 0.55,
            "grid.color": LIGHT,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.pad": 3,
            "ytick.major.pad": ypad,
            "axes.axisbelow": True,
        },
    )


def title(ax, i, name):
    ax.set_title(f"({chr(97+i)})  {name}", loc="left", fontweight="bold", pad=6)


def zero_label(x, _):
    return "0" if abs(x) < 1e-9 else f"{x:.2f}".replace("-", "−")


def figure_1_ap_overview(data):
    fig, axes = plt.subplots(2, 1, figsize=(7.35, 5.26))
    fig.subplots_adjust(left=0.22, right=0.99, bottom=0.17, top=0.88, hspace=0.61)
    bar = fig.add_axes([0.338, 0.077, 0.533, 0.025])
    # A common symmetric scale lets readers compare classifiers and datasets.
    cmap = sns.diverging_palette(273, 42, s=88, l=36, center="light", as_cmap=True)
    lim = max(0.12, np.ceil(data.mean_delta.abs().max() * 100) / 100)
    for i, (m, model) in enumerate(MODELS.items()):
        ax = axes[i]
        q = data[data.model.eq(m)].set_index(
            ["dataset", "generator", "candidate_regime"]
        )
        ix = pd.MultiIndex.from_product([DS, GEN, REGIMES], names=q.index.names)
        values = q.loc[ix, "mean_delta"].to_numpy().reshape(4, 9)
        sig = q.loc[ix, SIG].to_numpy().reshape(4, 9)
        labels = np.array(
            [
                [
                    (f"{x:+.3f}" if abs(x) >= 0.0005 else "0.000")
                    + ("*" if star else "")
                    for x, star in zip(row, marks)
                ]
                for row, marks in zip(values, sig)
            ]
        )
        sns.heatmap(
            values,
            ax=ax,
            vmin=-lim,
            vmax=lim,
            cmap=cmap,
            annot=labels,
            fmt="",
            annot_kws={"fontsize": 8.6},
            linewidths=0.7,
            linecolor="white",
            xticklabels=["Syn.", "+1×", "+3×"] * 3,
            yticklabels=list(DS.values()),
            cbar=(i == 0),
            cbar_ax=bar if i == 0 else None,
            cbar_kws={"orientation": "horizontal", "ticks": np.linspace(-lim, lim, 5)},
        )
        ax.tick_params(axis="both", length=0, labelrotation=0)
        for x in [3, 6]:
            ax.axvline(x, color="white", lw=3.4)
        for j, label in enumerate(GEN.values()):
            ax.text(1.5 + 3 * j, -0.30, label, ha="center", va="center", fontsize=9.6)
        ax.set_title(
            f"({chr(97+i)})  {model}",
            loc="left",
            pad=23,
            fontsize=11,
            fontweight="bold",
        )
    bar.set_xlabel("Mean AP change from real-only training", labelpad=4)
    return fig


def figure_2_classifier_comparison(s):
    """Capped bars denote corrected intervals and shaded bars denote observed ranges."""
    configure(xtick=8.4, ytick=8.8, legend=9.4, axis=9, ypad=3.5)
    fig = plt.figure(figsize=(8.2, 3.85))
    panels = [
        fig.add_axes([0.165, 0.158, 0.337, 0.617]),
        fig.add_axes([0.658, 0.158, 0.337, 0.617]),
    ]
    keys = list(DS)
    groups = [(g, q) for q in (0.1, 1.0) for g in ("Copula", "TVAE")]
    entries = list(DS.values()), [f"{g}, {q:.0%}" for g, q in groups]
    heads = ["(a)  Copula replacement", "(b)  Give Me Some Credit"]
    subs = ["Full training fold · 50 splits · 95% CIs", "5 folds · observed ranges"]
    for j, ax in enumerate(panels):
        ax.set_title(heads[j], loc="left", pad=18, fontweight="bold")
        ax.text(
            0, 1.028, subs[j], transform=ax.transAxes, fontsize=8.6, color="#43576A"
        )
        ax.grid(False)
        ax.set_xlim([(-0.155, 0.059), (-0.255, 0.082)][j])
        ax.set_xticks(
            [
                [-0.15, -0.10, -0.05, 0, 0.05],
                [-0.25, -0.20, -0.15, -0.10, -0.05, 0, 0.05],
            ][j]
        )
        ax.xaxis.set_major_formatter(FuncFormatter(zero_label))
        ax.set_ylim(3.49, -0.49)
        ax.set_yticks(range(4), entries[j])
        for y in [0.5, 1.5, 2.5]:
            ax.axhline(y, color=LIGHT, lw=0.65)
        ax.axvline(0, color="#556B7C", lw=0.95, dashes=(3, 2), zorder=1)
        for i, (model, (_, color, marker)) in enumerate(CLASSIFIERS.items()):
            v = s[s.model.eq(model)]
            if j == 0:
                rows = v[v.panel.eq("a")].set_index("dataset").loc[keys]
            else:
                rows = (
                    v[v.panel.eq("b")]
                    .set_index(["generator", "training_fraction"])
                    .loc[groups]
                )
            if rows.low.min() < ax.get_xlim()[0] or rows.high.max() > ax.get_xlim()[1]:
                raise ValueError(
                    "Plot limits would hide observations. Check data and update axes."
                )
            y = np.arange(4) + (i - 1) * 0.256
            if j == 0:
                ax.errorbar(
                    rows.mean_delta,
                    y,
                    xerr=[rows.mean_delta - rows.low, rows.high - rows.mean_delta],
                    fmt="none",
                    color=color,
                    lw=1.25,
                    capsize=2.45,
                    capthick=1.05,
                    zorder=2,
                )
            else:
                ax.hlines(
                    y, rows.low, rows.high, color=color, lw=4.3, alpha=0.38, zorder=2
                )
            ax.scatter(
                rows.mean_delta,
                y,
                marker=marker,
                color=color,
                s=39 if marker == "^" else 30,
                edgecolor="white",
                lw=0.6,
                zorder=3,
            )
        ax.set_xlabel("AP change from real-only training", labelpad=5)
    handles = [
        Line2D([], [], color=color, marker=marker, markersize=6, lw=0, label=name)
        for name, color, marker in CLASSIFIERS.values()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.529, 0.988),
        ncol=3,
        frameon=False,
        handlelength=0.9,
        columnspacing=2.5,
        handletextpad=0.45,
    )
    return fig


def plot_series(ax, vals, case, offset, paired, average, lower, upper):
    """Offset paired estimates slightly to separate error bars at the same fraction."""
    col, mark, linestyle = STYLE[case]
    if not paired and case == SYN:
        linestyle = (0, (4, 2))
    vals["x"] = 100 * vals.training_fraction + offset
    x, y = vals.x.to_numpy(), vals[average].to_numpy()
    low, high = vals[lower].to_numpy(), vals[upper].to_numpy()
    if paired:
        ax.errorbar(
            x,
            y,
            yerr=[y - low, high - y],
            fmt="none",
            color=col,
            elinewidth=1.05,
            capsize=1.9,
            capthick=1.0,
            zorder=2,
        )
    else:
        ax.fill_between(x, low, high, color=col, linewidth=0, alpha=0.155, zorder=1)
    sns.lineplot(
        data=vals,
        x="x",
        y=average,
        ax=ax,
        estimator=None,
        errorbar=None,
        color=col,
        marker=mark,
        markersize=5.1,
        markeredgecolor="white",
        markeredgewidth=0.45,
        linestyle=linestyle,
        linewidth=1.3,
        legend=False,
        sort=False,
        zorder=3,
    )


def fraction_panels(data, paired):
    """Repeated folds overlap, so each curve uses the intervals computed before plotting."""
    fig, axes = plt.subplots(4, 2, figsize=(7.25, 7.52), sharex=True, sharey="row")
    fig.subplots_adjust(
        left=0.131, right=0.984, top=0.866, bottom=0.077, wspace=0.126, hspace=0.50
    )
    cases = REGIMES if paired else [BASE, SYN]
    key, average, lower, upper = (
        ("candidate_regime", "mean_delta", "ci_low", "ci_high")
        if paired
        else ("regime", "mean_AP", "split_p05", "split_p95")
    )
    for i, (d, dname) in enumerate(DS.items()):
        sub = data[data.dataset.eq(d)]
        lo, hi = sub[lower].min(), sub[upper].max()
        if paired:
            lo, hi = min(0, lo), max(0, hi)
        pad = (hi - lo) * 0.095
        for j, (m, mname) in enumerate(MODELS.items()):
            ax = axes[i, j]
            ax.grid(False, axis="x")
            if paired:
                ax.axhline(0, color="#63717F", ls=(0, (3, 2)), lw=0.9, zorder=1)
            for k, case in enumerate(cases):
                vals = (
                    sub[sub.model.eq(m) & sub[key].eq(case)]
                    .sort_values("training_fraction")
                    .copy()
                )
                offset = (k - 1) * 3.0 if paired else 0
                plot_series(ax, vals, case, offset, paired, average, lower, upper)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlim(1.5, 108.5)
            ax.set_xticks([10, 25, 50, 100])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 4, 5, 10]))
            ax.yaxis.set_major_formatter(FuncFormatter(zero_label))
            ax.set_xlabel("Real training fraction (%)" if i == 3 else "", labelpad=4)
            ax.set_ylabel(
                ("AP change" if paired else "Mean AP") if j == 0 else "", labelpad=4
            )
            title(ax, 2 * i + j, dname)
            if i == 0:
                box = ax.get_position()
                fig.text(
                    (box.x0 + box.x1) / 2,
                    0.928,
                    mname,
                    ha="center",
                    fontsize=11.2,
                    fontweight="bold",
                )
    handles = []
    for case in cases:
        col, mark, ls = STYLE[case]
        if not paired and case == SYN:
            ls = (0, (4, 2))
        name = {
            BASE: "Real-only",
            SYN: "Synthetic-only" if paired else "Copula-only",
            ONE: "Mixed +1×",
            THREE: "Mixed +3×",
        }[case]
        handles.append(
            Line2D([], [], color=col, marker=mark, ls=ls, lw=1.4, label=name, ms=5)
        )
    fig.legend(
        handles=handles,
        ncol=len(cases),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.557, 1.003),
        columnspacing=1.65,
        handlelength=2.4,
    )
    return fig


def figure_3_training_fractions(data):
    return fraction_panels(data, paired=True)


def figure_4_absolute_performance(data):
    return fraction_panels(data, paired=False)


def figure_5_categorical_encoding(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 4.04))
    fig.subplots_adjust(
        left=0.207, right=0.902, bottom=0.105, top=0.90, hspace=0.48, wspace=0.50
    )
    for i, d in enumerate(CATS):
        for j, (metric, name) in enumerate(METRICS.items()):
            ax = axes[i, j]
            sub = (
                data[data.dataset.eq(d) & data.metric.eq(metric)]
                .set_index("pipeline")
                .loc[ENC]
                .copy()
            )
            sub["position"] = np.arange(4)
            sub = sub.reset_index()
            ax.grid(False, axis="x")
            sns.scatterplot(
                data=sub,
                ax=ax,
                x="score",
                y="position",
                hue="pipeline",
                style="pipeline",
                hue_order=ENC,
                style_order=ENC,
                markers=["o", "^", "s", "D"],
                palette=[SLATE, PURPLE, BLUE, ORANGE],
                legend=False,
                s=46,
                linewidth=0.55,
                edgecolor="white",
                zorder=3,
            )
            for pos, val in enumerate(sub.score):
                ax.text(
                    1.04,
                    pos,
                    f"{val:.4f}",
                    transform=ax.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    fontsize=8.5,
                    color=INK,
                )
            ax.set_yticks(range(4), ENC if j == 0 else [""] * 4)
            ax.set_ylim(3.56, -0.56)
            ax.set_ylabel("")
            ax.set_xlabel("")
            ax.margins(x=0.105)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            title(ax, 2 * i + j, DS[d] + "  /  " + ("AP" if j == 0 else name))
    return fig


def figure_6_preprocessing(data):
    """Pair each split across the three preprocessing conditions."""
    configure(xtick=8.7, ytick=8.4, legend=8.7, axis=9, ypad=3)
    real, syn, delta, means, radius = preprocessing_effects(data)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.45, 2.75))
    fig.subplots_adjust(left=0.067, right=0.994, bottom=0.181, top=0.846, wspace=0.262)
    x = np.arange(3)
    for ax, title in (
        (a, "(a)  Mean average precision"),
        (b, "(b)  Copula minus real AP"),
    ):
        ax.set_title(title, loc="left", fontweight="bold", pad=9)
        ax.grid(False, axis="x")
        ax.set_xticks(x, labels=STEPS)
        ax.set_xlim(-0.31, 2.36)
    for values, dx, lab, col, mark in [
        (real, -0.065, "Real-only", SLATE, "D"),
        (syn, 0.065, "Copula-only", BLUE, "o"),
    ]:
        center = values.mean(axis=0)
        lo, hi = np.quantile(values, [0.05, 0.95], axis=0)
        a.errorbar(
            x + dx,
            center,
            yerr=[center - lo, hi - center],
            color=col,
            elinewidth=1.15,
            capsize=3,
            capthick=1.15,
            marker=mark,
            ms=5.6,
            mec="white",
            mew=0.8,
            lw=1.65,
            zorder=4,
            label=lab,
        )
    a.set_ylim(0.28, 0.404)
    a.set_yticks(np.arange(0.28, 0.401, 0.02))
    a.legend(
        loc="lower right",
        frameon=False,
        ncol=1,
        borderaxespad=0.35,
        handlelength=2,
        handletextpad=0.55,
        labelspacing=0.55,
    )
    split_data = pd.DataFrame(
        {
            "step": np.tile(x, len(delta)),
            "delta": delta.ravel(),
            "split": np.repeat(np.arange(len(delta)), 3),
        }
    )
    sns.lineplot(
        data=split_data,
        x="step",
        y="delta",
        units="split",
        estimator=None,
        ax=b,
        lw=0.64,
        alpha=0.38,
        color="#7C92A5",
        legend=False,
        zorder=2,
    )
    b.axhline(0, ls=(0, (4, 2)), lw=1, color=INK, zorder=3)
    b.errorbar(
        x,
        means,
        yerr=radius,
        color=RED,
        capsize=3.5,
        capthick=1.3,
        elinewidth=1.4,
        lw=1.8,
        marker="o",
        ms=5.7,
        mec="white",
        mew=1,
        zorder=5,
    )
    for i, y in enumerate(means):
        xp, yp = [(11, 11), (10, 10), (0, -10)][i]
        b.annotate(
            f"{y:+.4f}".replace("-", "−"),
            (i, y),
            (xp, yp),
            textcoords="offset points",
            ha="left" if i < 2 else "center",
            va="bottom" if i < 2 else "top",
            fontsize=8.5,
            fontweight="bold",
            color=RED,
            zorder=6,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.45),
        )
    b.set_ylim(min(-0.0265, delta.min() - 0.002), max(0.0625, delta.max() + 0.003))
    b.set_yticks(np.arange(-0.02, 0.061, 0.02))
    b.yaxis.set_major_formatter(FuncFormatter(zero_label))
    b.set_xlabel("")
    b.set_ylabel("")
    return fig


def figure_s1_copula_effects(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 3.35))
    fig.subplots_adjust(left=0.219, right=0.985, bottom=0.147, top=0.777, wspace=0.19)
    keys = []
    for j, (metric, name) in enumerate(METRICS.items()):
        ax = axes[j]
        rows = data[data.metric.eq(metric)]
        ax.grid(False)
        ax.axvline(0, color="#5F6970", ls=(0, (3, 2)), lw=0.95)
        for y in [0.5, 1.5, 2.5]:
            ax.axhline(y, color=LIGHT, lw=0.55)
        for k, (model, col, mark) in enumerate(zip(MODELS, [ORANGE, BLUE], ["o", "s"])):
            vals = rows[rows.model.eq(model)].set_index("dataset").loc[list(DS)].copy()
            vals["y"] = np.arange(4) + (k - 0.5) * 0.35
            ax.errorbar(
                vals.mean_delta,
                vals.y,
                xerr=[vals.mean_delta - vals.ci_low, vals.ci_high - vals.mean_delta],
                fmt="none",
                elinewidth=1.25,
                capsize=2.5,
                capthick=1.1,
                color=col,
                zorder=2,
            )
            sns.scatterplot(
                data=vals,
                x="mean_delta",
                y="y",
                ax=ax,
                s=39,
                marker=mark,
                color=col,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
                legend=False,
            )
            if j == 0:
                keys.append(
                    Line2D(
                        [],
                        [],
                        color=col,
                        marker=mark,
                        label=MODELS[model],
                        lw=1.3,
                        ms=5.5,
                    )
                )
        ax.set_yticks(range(4), list(DS.values()) if j == 0 else [""] * 4)
        ax.set_ylim(3.52, -0.52)
        ax.set_ylabel("")
        ax.set_xlabel("Paired change", labelpad=5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 4, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(zero_label))
        ax.margins(x=0.065)
        title(ax, j, name)
    fig.legend(
        handles=keys,
        ncol=2,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.60, 1),
    )
    return fig


def read_inputs(args):
    folder = args.main_dir or detect_main()
    print(f"Main results: {folder.resolve()}")
    main = load(folder / "fold_scores.csv")
    validate_folds(main, "target_order")
    pairs = classifier_pairs(
        main,
        load(args.xgb_dir / "fold_scores.csv"),
        load(args.tvae_dir / "fold_scores.csv"),
    )
    comparison = comparison_summary(pairs)
    if args.comparison_only:
        return pairs, {figure_2_classifier_comparison: comparison}

    tests = load(folder / "paired_tests_vs_real.csv")
    ordinal = load(args.encoding_dir / "ordinal_fold_scores.csv")
    onehot = load(args.encoding_dir / "onehot_fold_scores.csv")
    validate_folds(ordinal, "ordinal")
    validate_folds(onehot, "onehot")
    verify_paired(main, tests, "target_order")
    verify_paired(
        ordinal, load(args.encoding_dir / "ordinal_paired_results.csv"), "ordinal"
    )
    verify_comparison(comparison, tests, args.xgb_dir, args.tvae_dir)
    ap = tests[tests.metric.eq("AUPRC")]
    copula_ap = ap[ap.generator.eq(COP)]
    plots = {
        figure_1_ap_overview: ap[ap.training_fraction.eq(1)],
        figure_2_classifier_comparison: comparison,
        figure_3_training_fractions: copula_ap,
        figure_4_absolute_performance: absolute_scores(main, copula_ap),
        figure_5_categorical_encoding: encoding_scores(main, ordinal, onehot),
        figure_6_preprocessing: preprocessing_scores(args.mechanism_dir, main),
    }
    if args.appendix:
        plots[figure_s1_copula_effects] = tests[
            tests.training_fraction.eq(1)
            & tests.generator.eq(COP)
            & tests.candidate_regime.eq(SYN)
        ]
    return pairs, plots


def save_plot(draw, table, folder):
    """The function name is the filename used by the manuscript."""
    name = draw.__name__
    pad = {figure_2_classifier_comparison: 0.06, figure_6_preprocessing: 0.055}.get(
        draw, 0.08
    )
    options = dict(bbox_inches="tight", pad_inches=pad, facecolor="white")
    with mpl.rc_context():
        configure()
        fig = draw(table)
        try:
            fig.savefig(
                folder / f"{name}.pdf",
                metadata={"Title": name, "CreationDate": None},
                **options,
            )
            fig.savefig(folder / f"{name}.png", dpi=600, **options)
        finally:
            plt.close(fig)
    print(f"  {name}  (PDF, PNG, CSV)")


def build(args):
    pairs, plots = read_inputs(args)
    output = args.out_dir
    output.mkdir(exist_ok=True, parents=True)
    # Save only after validation and plotting succeed, so an incomplete run cannot replace plots.
    with TemporaryDirectory(dir=output) as folder:
        stage = Path(folder)
        pairs.to_csv(
            stage / "classifier_comparison.csv", index=False, lineterminator="\n"
        )
        print(f"  classifier_comparison.csv  ({len(pairs)} paired scores)")
        for draw, table in plots.items():
            table.to_csv(
                stage / f"{draw.__name__}.csv", index=False, lineterminator="\n"
            )
            if not args.comparison_only:
                save_plot(draw, table, stage)
        if not args.comparison_only:
            report = {
                "versions": {
                    "python": platform.python_version(),
                    "matplotlib": mpl.__version__,
                    "seaborn": sns.__version__,
                    "numpy": np.__version__,
                    "scipy": scipy.__version__,
                    "pandas": pd.__version__,
                },
                "plot_rows": {draw.__name__: len(data) for draw, data in plots.items()},
                "comparison_pairs": len(pairs),
                "stars_figure1": int(plots[figure_1_ap_overview][SIG].sum()),
                "AUPRC": "Noninterpolated average precision (AP)",
                "intervals": "Unadjusted corrected 95% intervals in 2a, 3, 6b and S1.",
                "ranges": "Observed range in 2b. Empirical 5th and 95th percentiles in 4 and 6a.",
            }
            (stage / "figure_validation.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
        files = sorted(stage.iterdir())
        file_count = len(files)
        for file in files:
            file.replace(output / file.name)
    if args.comparison_only:
        print("  figure_2_classifier_comparison.csv  (24 estimates)")
    print(f"Saved {file_count} files to {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--main-dir", type=Path, help="Completed fixed-C main results directory"
    )
    parser.add_argument("--xgb-dir", type=Path, default=RESULTS / "revision_xgboost")
    parser.add_argument("--tvae-dir", type=Path, default=RESULTS / "revision_tvae")
    parser.add_argument(
        "--mechanism-dir", type=Path, default=RESULTS / "revision_mechanism"
    )
    parser.add_argument("--encoding-dir", type=Path, default=PAPER / "data")
    parser.add_argument("--out-dir", type=Path, default=PAPER / "figures")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--appendix", action="store_true", help="Also produce Figure S1")
    mode.add_argument(
        "--comparison-only",
        action="store_true",
        help="Rebuild only the 660 comparison pairs and the 24 Figure 2 estimates",
    )
    parser.add_argument(
        "--saved",
        action="store_true",
        help="Reproduce the paper figures using the saved experimental results.",
    )

    args = parser.parse_args()

    # One can reproduce the figures without rerunning the experiments
    # By default, the script continues to use locally generated results
    if args.saved:
        scores = PAPER / "scores"
        args.main_dir = scores / "main"
        args.xgb_dir = scores / "xgboost"
        args.tvae_dir = scores / "tvae"
        args.mechanism_dir = scores / "mechanism"
    try:
        build(args)
    except PermissionError as error:
        sys.exit(
            f"Cannot access {error.filename}. If the file is open in Excel or a PDF "
            "viewer, close it and retry. Otherwise check folder permissions."
        )
    except (OSError, ValueError, KeyError, AssertionError) as error:
        sys.exit(f"Figure build stopped: {error}")


if __name__ == "__main__":
    main()
