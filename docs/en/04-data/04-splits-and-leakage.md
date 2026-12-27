<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/04-splits-and-leakage.md) · [Previous: Cleaning data](../04-data/03-cleaning.md) · [Next: Feature engineering](../04-data/05-feature-engineering.md)
<!-- /nav -->

# Splits and data leakage

## What you will learn

- Why we split data into three parts, and the role of each.
- Four forms of data leakage and how to detect them.
- Proving that leakage creates high accuracy out of random numbers.

## The problem

Your model reached 98% accuracy and you celebrated. Then you released it and accuracy fell to 61%. Where did it go? It was never there. Information from the test had leaked into training, so you examined the model with questions whose answers it had seen. This mistake is common and has been found in published research across many fields [1].

## An everyday example

A teacher gives students practice questions, then a mock exam, then a final. If the final's questions appear in the practice, the marks will be wonderful and nobody will know who understood and who memorised. If the same mock exam is repeated ten times until all pass, it has become practice too. So the final stays in a sealed envelope until the last day.

## The idea in a picture

```mermaid
flowchart LR
    D["All data"] --> T["Train 70%"]
    D --> V["Validation 15%"]
    D --> X["Test 15%"]
    T -->|"learns weights"| M["Model"]
    V -->|"you choose settings"| M
    X -->|"once, at the end"| R["The reported number"]
    M --> R
```

## Explanation

**The three parts.** The model learns from the **training** set. You choose settings by the **validation** set, such as the number of epochs and the model size. The **test** set is used only once, at the end, to learn how the model will do on new data. The shares are flexible: with a million examples 1% may be enough for testing, because the count matters and not the share.

**Forms of leakage:**

| Type | Example | Cure |
|---|---|---|
| Processing before splitting | computing the mean or selecting features from all data | split first, compute from training only |
| Duplicates | the same image in both parts | remove duplicates before splitting |
| Groups | images of one patient in both parts | split by patient, not by image |
| Time | training on the future, testing on the past | make the test later than training |

There is a fifth, hidden type: **a column that knows the answer**. Suppose you predict whether a patient will be admitted, and the table has a "room number" column. The model will look brilliant, but that column does not exist at the time of a real prediction. Ask of every column: do I know this value **at the moment** I need the prediction?

**Stratified splitting.** If only 2% of examples are positive, the test part may by chance contain none. A stratified split keeps the same proportion in every part.

**Warning signs.** Be suspicious if the result is far better than expected, if a single feature explains almost everything, or if there is a large gap between the test and real use.

## Try it in code

A shocking experiment: 100 examples and 10,000 features, all **random** numbers unrelated to the answer. The only honest accuracy is about 50%. We select the best 20 features in two ways:

```python
import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X, y = rng.normal(size=(100, 10_000)), np.tile([0, 1], 50)

leaky_X = SelectKBest(k=20).fit_transform(X, y)              # wrong: it saw every example's answer
leaky = cross_val_score(LogisticRegression(), leaky_X, y, cv=5).mean()

honest_model = make_pipeline(SelectKBest(k=20), LogisticRegression())
honest = cross_val_score(honest_model, X, y, cv=5).mean()    # selects features inside each training part
print(f"leaky={leaky:.2f} honest={honest:.2f} truth=0.50")
```

```text
leaky=0.92 honest=0.42 truth=0.50
```

The two pieces of code look almost the same, and the first "discovered" a pattern in pure noise. Always use `make_pipeline`, which guarantees that every step learns from training data alone. Now group leakage:

```python
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsClassifier

patients = np.repeat(np.arange(40), 10)                      # 40 patients, 10 images each
labels = rng.permutation(np.tile([0, 1], 20))[patients]
images = rng.normal(size=(40, 30))[patients] + 0.3 * rng.normal(size=(400, 30))

knn = KNeighborsClassifier(1)
by_image = cross_val_score(knn, images, labels, cv=KFold(5, shuffle=True, random_state=0)).mean()
by_patient = cross_val_score(knn, images, labels, cv=GroupKFold(5), groups=patients).mean()
print(f"split by image={by_image:.2f} split by patient={by_patient:.2f}")
```

```text
split by image=1.00 split by patient=0.46
```

The model did not learn the disease. It recognised the patient. When a new patient arrived, it went back to guessing.

## Common mistakes

- **Looking at the test result after every experiment.** You are now tuning on it, and it has become validation.
- **Shuffling time-based data.** The model sees tomorrow in order to predict today.
- **Creating altered copies of images before splitting.** A copy lands in training while its original is in the test.
- **Forgetting to fix the seed.** The split changes each time, so you cannot compare two experiments.

## Exercises

**1.** You predict next month's sales with data from 2022 to 2026. How do you split it?

<details>
<summary>Solution</summary>

By time: train to the end of 2024, validate on 2025, and test on 2026. Do not shuffle the rows.

</details>

**2.** You computed the mean and deviation from all data and then split. Is this a big leak?

<details>
<summary>Solution</summary>

It is leakage, and its effect is usually small because the two numbers do not use the answers. The fix is easy, so there is no excuse to leave it. Selecting features by the answers, as you saw, has a huge effect.

</details>

**3.** A spam detector reaches 99.9%. You find that its most important feature is "message folder". What is wrong?

<details>
<summary>Solution</summary>

The old filter moved those messages to the spam folder, so the column is the answer itself. A new message has no folder yet, so remove the column.

</details>

## Summary

- Training is for learning, validation for choosing, and the test is used once.
- Split first and process afterwards, and use a pipeline.
- Split by person or by time if examples are related.
- A result better than expected deserves an investigation before a celebration.

## References

1. Kapoor, Narayanan (2022), [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048)
2. scikit-learn, [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html)
3. scikit-learn, [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/04-splits-and-leakage.md) · [Previous: Cleaning data](../04-data/03-cleaning.md) · [Next: Feature engineering](../04-data/05-feature-engineering.md)
<!-- /nav -->
