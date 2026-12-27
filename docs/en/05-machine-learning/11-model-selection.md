<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/11-model-selection.md) · [Previous: Dimensionality reduction and PCA](../05-machine-learning/10-pca.md) · [Next: The artificial neuron](../06-neural-networks/01-the-neuron.md)
<!-- /nav -->

# Model selection and tuning

## What you will learn

- Choosing a model and its settings without fooling yourself.
- Grid search and random search, and when to use each.
- A whole project, from data to report, on one page.

## The problem

You now know eight models, each with settings. You tried 200 combinations and the best scored 91%. How much of that is skill and how much is luck? If 200 people each flip a coin ten times, one of them will probably get 9 heads, and you will not call that person an expert. Trying many and taking the best does the same to your numbers.

## An everyday example

A school picks a pupil for a competition. It gives ten short tests and takes the one with the highest score. That high score is partly luck, so the pupil usually scores lower in the competition. They did not get weaker. The first number was optimistic **because we chose it for being high**. That is why you need a final test that played no part in the choice.

## The idea in a picture

```mermaid
flowchart TD
    D["All data"] --> T["Test, locked"]
    D --> R["Training"]
    R --> B["Baseline"]
    B --> S["Try models and settings by cross-validation"]
    S --> C["Choose one"]
    C --> F["Train it on all training data"]
    F --> E["Measure it once"]
    T --> E
```

## Explanation

**Parameters and hyperparameters.** Weights are **parameters** the model learns. Tree depth, the value of k and the learning rate are **hyperparameters** you choose. We choose them by cross-validation and not by intuition.

**Grid search** tries every combination. Three settings with five values each mean 125 combinations, and with five folds 625 trainings. **Random search** draws a fixed number of combinations. It is often better when only one or two settings matter, because every attempt tries a new value of the important setting instead of repeating the same five.

Search on a logarithmic scale for settings that span orders of magnitude: 0.001, 0.01, 0.1. If the best value lies on the edge of the range, widen it.

**Is the difference real?** Compare the two models on the **same** folds and look at the differences fold by fold. If the difference is smaller than its wobble, choose the simpler or faster one. A common rule: take the simplest model whose score is within one standard error of the best.

**Accuracy is not everything.** Include prediction time, memory, ease of explanation, ease of maintenance and performance for each group of people separately. A model that is 0.2% better and a hundred times slower may be a poor choice.

**Where do you start?**

| Your data | Start with | Then try |
|---|---|---|
| small table | linear or logistic | forest, SVM |
| medium or large table | random forest | Gradient boosting |
| short text | Naive Bayes | a pretrained language model |
| images or audio | a pretrained model | fine-tuning it on your data |
| no answers | K-Means, PCA | DBSCAN |

## Try it in code

First we measure how optimistic "the best score" is: 200 models that guess at random on 100 examples.

```python
import numpy as np
rng = np.random.default_rng(0)
valid, test = rng.integers(0, 2, 100), rng.integers(0, 2, 10_000)
scores = [(rng.integers(0, 2, 100) == valid).mean() for _ in range(200)]
print(f"best of 200 guessers: validation={max(scores):.2f} real={(rng.integers(0, 2, 10_000) == test).mean():.2f}")
```

```text
best of 200 guessers: validation=0.61 real=0.50
```

A guesser that knows nothing looked as if it had learned. Now a whole project: a baseline, three models, tuning, then a single test.

```python
from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
folds = StratifiedKFold(5, shuffle=True, random_state=0)
models = {
    "baseline": DummyClassifier(),
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "svm": make_pipeline(StandardScaler(), SVC()),
    "forest": RandomForestClassifier(200, random_state=0, n_jobs=2),
}
results = {name: cross_val_score(m, X_train, y_train, cv=folds) for name, m in models.items()}
for name, s in results.items():
    print(f"{name:9} {s.mean():.3f} ± {s.std(ddof=1) / 5 ** 0.5:.3f}")
gap = results["logistic"] - results["svm"]
print(f"logistic - svm, fold by fold: {gap.round(3)} mean={gap.mean():.3f}")
```

```text
baseline  0.627 ± 0.002
logistic  0.981 ± 0.006
svm       0.981 ± 0.006
forest    0.962 ± 0.004
logistic - svm, fold by fold: [ 0.     0.012  0.     0.    -0.012] mean=0.000
```

The difference between the first two models is small and wobbles between folds. We choose the logistic model because it is simpler and its weights can be read. Then we tune the regularisation strength:

```python
search = RandomizedSearchCV(models["logistic"], {"logisticregression__C": loguniform(1e-3, 1e3)}, n_iter=20, cv=folds, random_state=0)
search.fit(X_train, y_train)
print(f"best C={search.best_params_['logisticregression__C']:.3f} validation={search.best_score_:.3f}")
accuracy = search.score(X_test, y_test)
error = 1.96 * (accuracy * (1 - accuracy) / len(y_test)) ** 0.5
print(f"test, once: {accuracy:.3f} ± {error:.3f} on {len(y_test)} examples")
```

```text
best C=0.348 validation=0.981
test, once: 0.965 ± 0.030 on 143 examples
```

That last line is what goes in the report: a number, a confidence interval, the sample size, and the fact that it was measured once.

## Common mistakes

- **Publishing the best validation score as the model's performance.** It is optimistic because it was selected.
- **Going back to tuning after seeing the test.** The test becomes validation, and you need new data.
- **Tuning your model carefully and comparing it with a rival on default settings.** That is an unfair comparison.
- **Forgetting the baseline.**

## Exercises

**1.** Four settings with 6 values each, 5 folds, and 10 seconds per training. How long does grid search take?

<details>
<summary>Solution</summary>

$6^4 \times 5 \times 10 = 64{,}800$ seconds, or 18 hours. A random search with 50 attempts takes about 42 minutes.

</details>

**2.** Model A: 0.912 ± 0.010, model B: 0.915 ± 0.011, and B is thirty times slower. Which do you choose?

<details>
<summary>Solution</summary>

A. The difference is far smaller than the uncertainty, and the speed difference is certain.

</details>

**3.** You have only 150 examples and cannot set aside a large test. What is the solution?

<details>
<summary>Solution</summary>

Nested cross-validation: an inner loop chooses the settings, and an outer loop measures on folds the choice never saw. State that the uncertainty is large.

</details>

## Summary

- The best score out of many attempts is almost always optimistic.
- Choose by cross-validation, and measure on the test once.
- Random search is a practical alternative to grid search.
- When scores are close choose the simpler model, and report the number with its uncertainty.

## References

1. scikit-learn, [Tuning the hyper-parameters of an estimator](https://scikit-learn.org/stable/modules/grid_search.html)
2. Bergstra, Bengio (2012), [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html)
3. Cawley, Talbot (2010), [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/11-model-selection.md) · [Previous: Dimensionality reduction and PCA](../05-machine-learning/10-pca.md) · [Next: The artificial neuron](../06-neural-networks/01-the-neuron.md)
<!-- /nav -->
