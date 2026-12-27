<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/07-pipelines.md) · [Previous: Labelling and label quality](../04-data/06-labeling.md) · [Next: Linear regression](../05-machine-learning/01-linear-regression.md)
<!-- /nav -->

# Building a reproducible data pipeline

## What you will learn

- Building a data pipeline that gives the same result every time.
- Detecting changed files with a digital fingerprint.
- Adding checks that stop broken data before it reaches training.

## The problem

Your model worked last month. Today you retrained with the same code and the result is worse. Did the data change? The split? Did you delete rows by hand in Excel and forget? If there is a single manual step between the raw file and the model, you will never know. In science, a result that cannot be repeated is not a result.

## An everyday example

A dairy factory: milk enters at one end and passes through fixed stations: inspection, pasteurising, bottling. Every bottle has a number that tells you the farm and the day. If a problem appears, they find its source in minutes. If each worker added something according to mood, that would be impossible. A data pipeline is the same kind of factory, and its stations are functions.

## The idea in a picture

```mermaid
flowchart LR
    R["Raw, never modified"] --> V["Validate"]
    V -->|"broken"| S["Stop with a clear reason"]
    V --> C["Clean"]
    C --> P["Split by stable hash"]
    P --> O["Ready files and a manifest"]
```

## Explanation

**Four principles:**

1. **Raw is sacred.** Put the original files in `data/raw` and never modify them. Everything after them can be deleted and made again.
2. **Every step is code.** No clicks and no hand edits. If you need a manual correction, write it in a corrections file that the code reads.
3. **The result is deterministic.** The same input gives the same output, even in row order. Fix the random seed and sort before saving.
4. **Fail early and clearly.** Stopping now with a message beats a bad model after ten hours.

**A hash.** A function such as SHA-256 takes a file of any size and gives a short text of fixed length. Change a single letter and the whole hash changes. Record the hash of each file with your experiment's results, and a year later you will know whether the data is the same.

**Splitting by hash.** A random split with a seed changes completely if you add one row, so examples move from test to training. Instead, compute the hash of each example's **identifier** and put it in the test if the hash falls in the first 20%. Every example stays in its part forever, whatever you add later. And if the identifier is the patient's number, you have solved group leakage too.

**Validation.** Write down what you assume about the data: which columns exist, sensible ranges, the missing share, unique identifiers. The checks are cheap to run and catch most disasters.

**A manifest.** A small file saved with the output: the data source, its hash, the number of rows in each part, the run date and the code's commit. Large projects have special tools such as DVC, but the ideas are the same.

## Try it in code

```python
import hashlib, json
from pathlib import Path
import pandas as pd

def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def validate(table):
    problems = []
    if missing := {"id", "text", "label"} - set(table.columns):
        raise ValueError(f"missing columns: {missing}")
    if table["id"].duplicated().any():
        problems.append("duplicate ids")
    if not table["label"].isin([0, 1]).all():
        problems.append("labels outside 0 and 1")
    if problems:
        raise ValueError("; ".join(problems))

def is_test(identifier, share=0.2):
    return int(fingerprint(str(identifier).encode())[:8], 16) / 16 ** 8 < share

def build(raw_path, out):
    table = pd.read_csv(raw_path)
    validate(table)
    table["text"] = table["text"].str.strip().str.lower()
    table = table.sort_values("id")
    chosen = table["id"].map(is_test)
    out.mkdir(exist_ok=True)
    for name, part in [("train", table[~chosen]), ("test", table[chosen])]:
        part.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    manifest = {"raw": fingerprint(raw_path.read_bytes())[:8], "train": int((~chosen).sum()), "test": int(chosen.sum())}
    (out / "manifest.json").write_text(json.dumps(manifest))
    return manifest

def make_raw(n):
    rows = pd.DataFrame({"id": range(n), "text": [f" Example {i} " for i in range(n)], "label": [i % 2 for i in range(n)]})
    rows.to_csv("raw.csv", index=False, lineterminator="\n")

raw, out = Path("raw.csv"), Path("ready")
make_raw(1000)
first = build(raw, out); saved = fingerprint((out / "train.csv").read_bytes())
again = build(raw, out)
print(first)
print("same result again:", first == again and saved == fingerprint((out / "train.csv").read_bytes()))
```

```text
{'raw': '32b3cfdc', 'train': 788, 'test': 212}
same result again: True
```

Now we add 200 new rows and check that nothing moved between the parts, then break the file on purpose to see the check work:

```python
old_test = set(pd.read_csv(out / "test.csv")["id"])
make_raw(1200)
print(build(raw, out))
new_test = set(pd.read_csv(out / "test.csv")["id"])
print("nobody moved:", {i for i in new_test if i < 1000} == old_test)

broken = pd.read_csv(raw)
broken.loc[5, "label"] = 7
broken.loc[6, "id"] = 5
broken.to_csv("broken.csv", index=False)
try:
    build(Path("broken.csv"), out)
except ValueError as error:
    print("stopped:", error)
```

```text
{'raw': 'e72b2b09', 'train': 944, 'test': 256}
nobody moved: True
stopped: duplicate ids; labels outside 0 and 1
```

Notice that we also tried the check on broken data. If you have never seen a check fail, you do not know whether it works.

## Common mistakes

- **Using Python's `hash()` for splitting.** Its value for text changes from run to run. Use `hashlib`.
- **Saving the output over the raw file.** You lose the original with no way back.
- **Uploading large data to Git.** Upload the code, manifest and hash, and store the data somewhere suitable.
- **A warning that prints and stops nothing.** Nobody reads warnings in a thousand-line log.

## Exercises

**1.** Why did we get about 200 test rows out of 1,000 and not exactly 200?

<details>
<summary>Solution</summary>

Because each example is decided on its own with a 20% chance, so the count wobbles slightly. It is a small price for a stable split.

</details>

**2.** Add a check that stops the pipeline if more than 5% of the texts are empty.

<details>
<summary>Solution</summary>

Inside `validate`: `if table["text"].isna().mean() > 0.05: problems.append("too many empty texts")`. Try it on a file with 10% empty texts to be sure it stops.

</details>

**3.** You have 5 images per patient, with identifiers such as `p17-3`. What do you hash?

<details>
<summary>Solution</summary>

Only the patient number `p17`, so all of that patient's images stay in one part. Hashing the full identifier would scatter them across both.

</details>

## Summary

- Raw data is never modified, and every step after it is code you can rerun.
- A hash reveals any change, and a split based on it is stable.
- Checks stop broken data early, and you must see them fail once.
- Save a manifest with every output.

## References

1. Python Docs, [hashlib](https://docs.python.org/3/library/hashlib.html)
2. DVC, [Data Version Control documentation](https://dvc.org/doc)
3. Pineau et al. (2020), [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/07-pipelines.md) · [Previous: Labelling and label quality](../04-data/06-labeling.md) · [Next: Linear regression](../05-machine-learning/01-linear-regression.md)
<!-- /nav -->
