<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/04-experiment-tracking.md) · [Previous: ONNX](../23-mlops/03-onnx.md) · [Next: Monitoring and drift](../23-mlops/05-monitoring-and-drift.md)
<!-- /nav -->

# Experiment tracking

## What you will learn

- Why experiment results get lost, and how experiment tracking keeps them.
- What to record for each run: settings, metrics, a data fingerprint, and the code version.
- Picking the best experiment on validation data, and why the test set stays sealed until the end.

## The problem

Over a week you tried twenty settings: different depths, learning rates, data cleanups. One gave 94% accuracy. Which one? With which version of the data? Was it before or after fixing the cleaning bug? The notes are in a notebook, the numbers in messages, and the models have names like `model_final_v2_real.pkl`. A month later you cannot reproduce the result, or even be sure it was correct.

## An everyday example

A chemist's lab notebook: every experiment is recorded before it starts: the materials with their exact amounts, the temperature, the date, then the result. And a failed experiment is never erased: it is recorded because it is information too. Years later, any other chemist can repeat the experiment from the notebook alone.

## The idea in a picture

```mermaid
flowchart TB
    C["Settings"] --> R["Run"]
    D["Data fingerprint"] --> R
    V["Code version"] --> R
    R --> M["Validation metrics"]
    M --> L["Experiment log: one line per run"]
    L --> B["Pick the best on validation, then test once"]
```

## Explanation

**What to record.** For each run: a unique id, the date, all settings (not just the "defaults"), the random seed, the data fingerprint, the code version, and the metrics. A "data fingerprint" is a short number computed from the data's content itself (a hash function such as SHA-256): any change, even one number, changes the fingerprint. This way you know for certain that two experiments used the same data.

**A log that is never erased.** Every run is appended as a new line to the log, and no old line is edited. Failed experiments stay: they tell you what was tried and did not work, so you do not repeat it. Tools such as MLflow and Weights & Biases do this with interfaces and charts, but the idea can be implemented with a simple text file, one JSON line per run, as we will do.

**Validation to choose, test to judge.** We split the data three ways (module 04): training, validation and test. We pick the best setting by the validation metric. The test data stays "sealed" until the end, and we use it once, only for the chosen model. If we chose by the test, its number would become optimistic: among twenty experiments, some look better by luck on this particular sample.

## Work it out by hand

Twenty experiments whose true accuracy is all 90%, but measuring each on 300 examples has a random error with a deviation of about 1.7 points. The highest of twenty measurements usually lands about 1.9 deviations above the mean: about 93%. If you choose by the test and announce 93%, you announced luck, not improvement. So the test is used once, after choosing.

## Try it in code

```python
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

digits = load_digits()
x_rest, x_test, y_rest, y_test = train_test_split(digits.data, digits.target, test_size=0.2, random_state=0)
x_train, x_val, y_train, y_val = train_test_split(x_rest, y_rest, test_size=0.25, random_state=0)
fingerprint = hashlib.sha256(np.ascontiguousarray(x_train).tobytes() + y_train.tobytes()).hexdigest()[:12]   # any change to the data changes the fingerprint

log = Path(tempfile.mkdtemp()) / "runs.jsonl"

def track(params, metrics):
    entry = {"run": sum(1 for _ in log.open()) + 1 if log.exists() else 1, "data": fingerprint, "params": params, "metrics": metrics}
    with log.open("a", encoding="utf8") as f:
        f.write(json.dumps(entry) + "\n")                             # append only; no old line is edited

for depth in (2, 4, 6, 8, 10, 14, None):
    for leaf in (1, 5, 20):
        model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(x_train, y_train)
        track({"max_depth": depth, "min_samples_leaf": leaf, "seed": 0},
              {"train": round(model.score(x_train, y_train), 3), "val": round(model.score(x_val, y_val), 3)})

runs = [json.loads(line) for line in log.open(encoding="utf8")]
print(f"{len(runs)} runs logged, all on data {runs[0]['data']}: {all(r['data'] == fingerprint for r in runs)}")
best = max(runs, key=lambda r: r["metrics"]["val"])
worst = min(runs, key=lambda r: r["metrics"]["val"])
print("worst run:", worst["params"], worst["metrics"])
print("best run: ", best["params"], best["metrics"])
chosen = DecisionTreeClassifier(**{k: v for k, v in best["params"].items() if k != "seed"}, random_state=0).fit(x_train, y_train)
print(f"retrained from the log alone, same validation score: {round(chosen.score(x_val, y_val), 3) == best['metrics']['val']}")
print(f"test, opened once for the chosen model: {chosen.score(x_test, y_test):.3f}")

changed = x_train.copy()
changed[0, 0] += 1
print("fingerprint after changing one pixel:", hashlib.sha256(np.ascontiguousarray(changed).tobytes() + y_train.tobytes()).hexdigest()[:12] != fingerprint)
```

```text
21 runs logged, all on data 220f616ab7c2: True
worst run: {'max_depth': 2, 'min_samples_leaf': 1, 'seed': 0} {'train': 0.331, 'val': 0.289}
best run:  {'max_depth': 14, 'min_samples_leaf': 1, 'seed': 0} {'train': 1.0, 'val': 0.836}
retrained from the log alone, same validation score: True
test, opened once for the chosen model: 0.819
fingerprint after changing one pixel: True
```

21 experiments were logged, all on the same data as the fingerprint proves. The worst is a depth-2 tree, and the best a deeper tree. From the log alone we retrained the best and got exactly the same result: this is what reproducibility means. Then we opened the test once. And changing one pixel in the data changed the fingerprint, so experiments on different data cannot be mixed without our noticing.

## Common mistakes

- **Recording results by hand after the experiment.** Settings and details get forgotten.
- **Deleting failed experiments.** You repeat them later without knowing.
- **No data fingerprint.** You do not know whether the data changed between two experiments.
- **Choosing with the test data.** An optimistic number reflecting luck.
- **Recording "default settings" without their values.** Defaults change between library versions.

## Exercises

**1.** Why do we record the random seed?

<details>
<summary>Solution</summary>

Because the results of many algorithms depend on it; without it we cannot reproduce the same result.

</details>

**2.** You tried 50 settings and chose by the test. Is the test number a fair estimate?

<details>
<summary>Solution</summary>

No: it is optimistic, because choosing from 50 picks the luckiest on this sample. A new, unused test is needed.

</details>

**3.** Two experiments have different data fingerprints and different accuracy. What do you conclude?

<details>
<summary>Solution</summary>

Nothing about the settings: the difference may come from the data. Compare only experiments on the same fingerprint.

</details>

## Summary

- Record for each run: settings, seed, data fingerprint and metrics.
- The log is append-only, and failed experiments stay.
- Choose by validation, and test once at the end.
- We measured: the best model was reproduced from the log alone with the same result.

## References

1. Zaharia et al. (2018), [Accelerating the Machine Learning Lifecycle with MLflow](https://people.eecs.berkeley.edu/~matei/papers/2018/ieee_mlflow.pdf)
2. Cawley & Talbot (2010), [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.org/papers/v11/cawley10a.html)
3. Pineau et al. (2020), [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/04-experiment-tracking.md) · [Previous: ONNX](../23-mlops/03-onnx.md) · [Next: Monitoring and drift](../23-mlops/05-monitoring-and-drift.md)
<!-- /nav -->
