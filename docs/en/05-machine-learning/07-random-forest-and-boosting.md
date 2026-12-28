<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/07-random-forest-and-boosting.md) · [Previous: Decision trees](../05-machine-learning/06-decision-trees.md) · [Next: Support vector machines](../05-machine-learning/08-svm.md)
<!-- /nav -->

# Random forests and boosting

## What you will learn

- Why a group of weak models beats one strong model.
- The difference between a random forest and boosting.
- Writing boosting from scratch in about ten lines.

## The problem

A single tree is easy to read but fickle: change a few examples and all of it changes. A small tree is stable but weak. We want the strength of the first and the stability of the second. The solution needs no new algorithm, only cooperation among many trees. In 2026 these models are still among the strongest choices for tabular data.

## An everyday example

A **forest** is like asking 300 people to guess an ox's weight. Each guess is off, but errors in both directions cancel and the average comes close to the truth, provided nobody copies from anyone. **Boosting** is like a team correcting a translation: the first writes a draft, the second corrects only its mistakes, the third corrects what remains. Each focuses on what the previous ones missed.

## The idea in a picture

```mermaid
flowchart TB
    subgraph F["Forest: in parallel"]
        D1["sample 1"] --> T1["tree"] --> V["average or vote"]
        D2["sample 2"] --> T2["tree"] --> V
    end
    subgraph B["Boosting: in sequence"]
        S1["small tree"] -->|"remaining error"| S2["small tree"] -->|"remaining error"| S3["small tree"]
    end
```

## Explanation

**A random forest** builds different deep trees and averages them. The differences come from two sources:

1. Each tree sees a sample drawn **with replacement** (bootstrap). About 37% of the examples are missing from it, and we can test it on them for free, which is called out-of-bag.
2. At each question the tree chooses from a small random subset of features. Without this, all trees would start with the same strong feature and look alike.

Averaging **reduces variance** and leaves bias unchanged, which is why we start with deep trees. Adding more trees does not normally cause overfitting. The benefit levels off and only the cost grows.

**Gradient boosting** builds small trees one after another, each predicting the **remaining error** of those before it. We add only a small part of each correction (the learning rate) to move carefully. It is really gradient descent in which every step is a tree instead of a weight update. The famous libraries XGBoost, LightGBM and CatBoost come from it.

| | Forest | Boosting |
|---|---|---|
| Built | in parallel | in sequence |
| Trees | deep | small |
| Mainly reduces | variance | bias |
| Too many trees | usually safe | may overfit |
| Tuning | works well at once | needs tuning and rewards it |

**Feature importance.** The library gives a ranking of features, but it is biased towards features with many values. A more honest way is **permutation importance**: shuffle one column in the validation data and see how much worse the result gets.

## Try it in code

First we write boosting ourselves:

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
x = rng.uniform(0, 6, (400, 1))
y = np.sin(x[:, 0]) + rng.normal(0, 0.1, 400)
x_train, x_valid, y_train, y_valid = x[:300], x[300:], y[:300], y[300:]

rate = 0.1
now_train, now_valid = np.full(300, y_train.mean()), np.full(100, y_train.mean())
for n in range(1, 301):
    tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(x_train, y_train - now_train)     # learns the remaining error
    now_train += rate * tree.predict(x_train)
    now_valid += rate * tree.predict(x_valid)
    if n in (1, 10, 50, 300):
        print(f"trees={n:3} train={np.mean((y_train - now_train) ** 2):.4f} valid={np.mean((y_valid - now_valid) ** 2):.4f}")
```

```text
trees=  1 train=0.4232 valid=0.4589
trees= 10 train=0.0965 valid=0.1065
trees= 50 train=0.0080 valid=0.0132
trees=300 train=0.0042 valid=0.0155
```

Each tree alone is very weak, and together they came close to the noise level of 0.01. Between 50 and 300 trees training kept improving while validation did not: that is the start of overfitting. Now a fair comparison on harder data:

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, labels = make_classification(3000, 20, n_informative=8, n_clusters_per_class=4, flip_y=0.02, random_state=0)
models = {
    "logistic": LogisticRegression(max_iter=1000),
    "one tree": DecisionTreeClassifier(random_state=0),
    "forest": RandomForestClassifier(200, random_state=0, n_jobs=2),
    "boosting": HistGradientBoostingClassifier(random_state=0),
}
for name, model in models.items():
    s = cross_val_score(model, X, labels, cv=5)
    print(f"{name:9} {s.mean():.3f} ± {s.std():.3f}")
```

```text
logistic  0.773 ± 0.006
one tree  0.772 ± 0.006
forest    0.867 ± 0.009
boosting  0.880 ± 0.008
```

## Common mistakes

- **Using a large learning rate with many trees** in boosting. Let early stopping choose the number.
- **Reading feature importance as causation.** Two similar features also share importance and both look weak.
- **Jumping to boosting before a simple baseline.**
- **Predicting values outside the training range.** Everything built from trees inherits this weakness.

## Exercises

**1.** Three independent models, each 70% accurate, decide by majority. What accuracy do you expect?

<details>
<summary>Solution</summary>

$0.7^3 + 3 \times 0.7^2 \times 0.3 = 0.343 + 0.441 = 0.784$. A free improvement, but it requires independent errors.

</details>

**2.** Why are about 37% of the examples missing from each tree?

<details>
<summary>Solution</summary>

The probability that an example is not drawn once is $1 - 1/n$, and over $n$ draws $(1-1/n)^n$, which approaches $e^{-1} \approx 0.368$.

</details>

**3.** Change `rate` to 1.0 in the code. What happens to validation?

<details>
<summary>Solution</summary>

The error drops quickly in the first trees and then rises, because the model chases noise. Small steps are slower and more accurate.

</details>

## Summary

- Averaging different models is better than one model.
- A forest reduces variance with nearly independent trees.
- Boosting corrects the remaining error step by step.
- Start with a forest, then try boosting with tuning and early stopping.

## References

1. scikit-learn, [Ensembles](https://scikit-learn.org/stable/modules/ensemble.html)
2. Breiman (2001), [Random Forests](https://doi.org/10.1023/A:1010933404324)
3. Chen, Guestrin (2016), [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/07-random-forest-and-boosting.md) · [Previous: Decision trees](../05-machine-learning/06-decision-trees.md) · [Next: Support vector machines](../05-machine-learning/08-svm.md)
<!-- /nav -->
