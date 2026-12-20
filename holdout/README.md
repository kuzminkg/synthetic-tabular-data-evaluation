# Internal holdout comparison

For each dataset, logistic regression and a random forest were fitted to the full development sample and then to a shared copula sample with the same class counts. All four models were evaluated on the same 20% holdout. The [protocol](reserved/protocol.md) was fixed after reviewing development results and earlier project records. It explains the limits of this internal evaluation.

The paper uses [the fixed comparison](reserved/check.py). The separate [model selection utility](../scripts/evaluate_holdout.py) chooses configurations using development scores.

## Check the saved results

Run this from the repository root with Python 3. No packages or raw data are needed.

```sh
python holdout/verify.py
```

The verifier checks the archived scripts and protocol against the [run manifest](records/manifest.json). It checks the training sample identifiers and seeds in the fit records, compares the [four result files](../for_paper/scores/holdout/) with checksums recorded when packaging the archive, and recalculates the AP and AUROC differences from the saved scores. It does not refit models or recompute bootstrap intervals.

With the project dependencies installed, the optional command below checks the bootstrap scoring functions against scikit-learn on 60 simulated samples.

```sh
python holdout/reserved/check.py --self-test
```

## Reproducing the original calculation

A fresh evaluation requires the original input files. The [manifest](records/manifest.json) lists the software versions used for this analysis. The runner uses only the input checksums from the [earlier development record](shared/primary/run.json). Its list of models belongs to that earlier run.

Place private copies of `cs-training.csv`, `UCI_Credit_Card.csv`, `adult.csv` and `HTRU_2.csv` in `../holdout-inputs/`. The holdout copy of HTRU2 included a header. The headerless development copy contains the same 17,898 rows in the same order. If starting with that headerless file in `data/`, the following Python snippet creates the matching private copy without overwriting any file.

```python
import hashlib
import json
from pathlib import Path

header = b"Profile_mean,Profile_stdev,Profile_skewness,Profile_kurtosis,DM_mean,DM_stdev,DM_skewness,DM_kurtosis,class\r\n"
contents = header + Path("data/HTRU_2.csv").read_bytes()
expected = json.loads(Path("holdout/shared/primary/run.json").read_text())["sha256"]["htru2"]
if hashlib.sha256(contents).hexdigest() != expected:
    raise ValueError("The reconstructed HTRU2 file differs from the original input.")
target = Path("../holdout-inputs/HTRU_2.csv")
target.parent.mkdir(exist_ok=True)
with target.open("xb") as stream:
    stream.write(contents)
```

The following command **fits and scores models**. Use it only for a fresh reproduction with two new output directories. Run Python with assertions enabled. Keep the private directory outside the repository because it contains individual row indices, outcomes and predictions.

```sh
python holdout/reserved/check.py --data-dir ../holdout-inputs --out ../holdout-summary --private-dir ../holdout-private --evaluate give_me_credit default_credit adult htru2
```
