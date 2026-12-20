"""Check archived holdout records without accessing raw data, predictions or models."""

import csv
import hashlib
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
SCORES = HERE.parent / "for_paper" / "scores" / "holdout"
# Total rows, holdout rows and positive outcomes in the holdout.
SIZES = {
    "give_me_credit": (150000, 30000, 2005),
    "default_credit": (30000, 6000, 1327),
    "adult": (32561, 6513, 1568),
    "htru2": (17898, 3580, 328),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_file(path, expected, *, csv_file=False):
    contents = path.read_bytes()
    if csv_file:
        # Windows Git checkouts may use CRLF for CSVs in for_paper.
        contents = contents.replace(b"\r\n", b"\n")
    require(hashlib.sha256(contents).hexdigest() == expected, f"File differs from archive: {path}")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_fit(dataset, n_train):
    data = rows(RECORDS / f"{dataset}_fit.csv")
    fits = {(r["model"], r["regime"]): r for r in data}
    expected = {(m, r) for m in ("LR", "RF") for r in ("real", "copula")}
    require(len(data) == 4 and set(fits) == expected, f"{dataset}: incomplete fit records")
    for r in data:
        require(r["dataset"] == dataset and int(r["n_fit"]) == int(r["n_real"]) == n_train,
                f"{dataset}: incorrect training sample size or label")
    for regime in ("real", "copula"):
        require(fits["LR", regime]["training_sha256"] == fits["RF", regime]["training_sha256"],
                f"{dataset}: {regime} training samples differ across classifiers")
    require(len({r["training_sha256"] for r in data}) == 2, f"{dataset}: expected two samples")
    require(len({r["generator_seed"] for r in data}) == 1, f"{dataset}: inconsistent generator seeds")
    for model in ("LR", "RF"):
        require(fits[model, "real"]["model_seed"] == fits[model, "copula"]["model_seed"],
                f"{dataset}: inconsistent {model} seeds")


def check_results(dataset, n_test, n_events, expected_hash):
    path = SCORES / f"{dataset}_results.csv"
    check_file(path, expected_hash, csv_file=True)
    data = rows(path)
    require(len(data) == 14, f"{dataset}: expected 14 estimates")
    for r in data:
        require(r["dataset"] == dataset and int(r["n_test"]) == n_test
                and int(r["n_events"]) == n_events and int(r["draws"]) == 5000
                and float(r["low"]) <= float(r["high"]), f"{dataset}: invalid result record")
    for metric in ("AP", "AUROC"):
        estimates = {r["statistic"]: float(r["estimate"]) for r in data if r["metric"] == metric}
        require(len(estimates) == 7, f"{dataset}: incomplete {metric} estimates")
        delta = {}
        for model in ("LR", "RF"):
            delta[model] = estimates[model + "_copula"] - estimates[model + "_real"]
            require(isclose(delta[model], estimates[model + "_difference"], abs_tol=1e-12, rel_tol=0),
                    f"{dataset}: inconsistent {model} change in {metric}")
        require(isclose(delta["LR"] - delta["RF"], estimates["LR_minus_RF_difference"],
                        abs_tol=1e-12, rel_tol=0), f"{dataset}: inconsistent {metric} contrast")
        if metric == "AP":
            print(f"{dataset}: {n_test:,} holdout rows, AP changes "
                  f"LR {delta['LR']:+.4f}, RF {delta['RF']:+.4f}")


def main():
    manifest = json.loads((RECORDS / "manifest.json").read_text(encoding="utf-8"))
    reference = json.loads((RECORDS / "summary_hashes.json").read_text(encoding="utf-8"))
    require(set(manifest["datasets"]) == set(reference) == set(SIZES), "Unexpected dataset list")
    check_file(HERE / "reserved" / "protocol.md", manifest["protocol_sha256"])
    check_file(HERE / "reserved" / "check.py", manifest["script_sha256"])
    check_file(HERE / "shared" / "compare.py", manifest["compare_sha256"])
    for dataset, (total, n_test, n_events) in SIZES.items():
        check_fit(dataset, total - n_test)
        check_results(dataset, n_test, n_events, reference[dataset])
    print("Verified all four internal holdout comparisons. No models were fitted or scored.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Verification failed: {exc}") from exc
