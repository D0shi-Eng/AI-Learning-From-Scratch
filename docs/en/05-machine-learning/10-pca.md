<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/10-pca.md) · [Previous: Clustering and k-means](../05-machine-learning/09-clustering.md) · [Next: Model selection and tuning](../05-machine-learning/11-model-selection.md)
<!-- /nav -->

# Dimensionality reduction and PCA

## What you will learn

- Squeezing dozens of columns into a few with the least loss.
- Understanding principal components geometrically and computing them yourself.
- When PCA helps, and when it throws away what you need.

## The problem

An image of a handwritten digit with 64 pixels is a point in a 64-dimensional space. You cannot draw it or picture it. Many of those dimensions are redundant: neighbouring pixels are often alike, and the corners are always empty. Can we describe each image with ten numbers instead of 64 and keep most of the information?

## An everyday example

You want to show a camel by its shadow on a wall. With the lamp in front you see a narrow shadow that tells you nothing. With the lamp at the side you see the hump, neck and legs, and everyone recognises it. Both shadows have only two dimensions, but the second angle kept the most variation. PCA searches for the best angle for the lamp.

## The idea in a picture

```mermaid
flowchart TB
    X["Data in many dimensions"] --> C["Subtract the mean"]
    C --> S["SVD"]
    S --> V["Directions ordered by variance"]
    V --> K["Keep the first k"]
    K --> Z["Compressed description"]
    Z -.->|"approximate rebuild"| X
```

## Explanation

**The idea.** PCA (principal component analysis) looks for the direction in which the data spreads the most: that is the first component. Then it looks for the most spread among directions **perpendicular** to the first, and so on. Each component is a weighted mix of the original columns.

**Why variance?** If a direction does not vary between examples, it does not help you tell them apart. Note that this is an assumption and not a law: a direction with little variance may be the one that matters for your question.

**The computation.** We subtract each column's mean and then apply the **SVD**, a factorisation that splits any matrix into three:

$$X = U S V^\top$$

The rows of $V^\top$ are the directions, ordered from the most to the least important. The squares of the numbers in $S$ give each direction's share of the variance. The compressed description is $Z = X V_k$, a matrix product of the kind you know. To rebuild, we multiply by $V_k^\top$ and add the mean.

**How many components do we keep?** Plot the cumulative explained variance and choose the number that reaches 90% or 95%. If PCA is a step before a model, choose the number by the validation result and not by a fixed percentage.

**Its uses:** drawing data in two dimensions, speeding up distance models such as KNN, reducing noise, and removing redundant columns. The same idea, that large matrices can be approximated by thin ones, appears in **LoRA**, a method for fine-tuning language models.

**Its limits.** PCA is linear: it cannot unroll data curled up like a scroll of paper. For drawing only, there are non-linear methods such as t-SNE and UMAP, but the distances between groups and their sizes in those pictures may mislead, so conclude nothing from them without another check.

## Work it out by hand

Four points: $(1,1)$, $(2,2)$, $(3,3)$ and $(4,4)$. All lie on a diagonal, so the direction $(1,1)/\sqrt2$ explains all the variance, and the perpendicular direction has none. One number per point is enough. The mean is $(2.5, 2.5)$, so $(4,4)$ becomes $(1.5,1.5)$, described by $1.5\sqrt2 \approx 2.12$. To rebuild: $2.12 \times (0.707, 0.707) + (2.5, 2.5) = (4, 4)$.

## Try it in code

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA

def pca(X, k):
    mean = X.mean(axis=0)
    _, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    share = S ** 2 / (S ** 2).sum()
    return (X - mean) @ Vt[:k].T, Vt[:k], mean, share

line = np.array([[1.0, 1], [2, 2], [3, 3], [4, 4]])
Z, V, _, share = pca(line, 1)
print("by hand:", np.abs(Z[-1]).round(2), "shares", np.abs(share).round(2))

X, y = load_digits(return_X_y=True)
for k in (2, 10, 21, 40):
    Z, V, mean, share = pca(X, k)
    error = np.abs(Z @ V + mean - X).mean()
    inside = cross_val_score(make_pipeline(PCA(k, random_state=0), KNeighborsClassifier(3)), X, y, cv=5).mean()
    print(f"k={k:2} variance kept={share[:k].sum():.2f} mean pixel error={error:.2f} KNN accuracy={inside:.3f}")
print(f"all 64 columns: KNN accuracy={cross_val_score(KNeighborsClassifier(3), X, y, cv=5).mean():.3f}")
```

```text
by hand: [2.12] shares [1. 0.]
k= 2 variance kept=0.29 mean pixel error=2.48 KNN accuracy=0.573
k=10 variance kept=0.74 mean pixel error=1.47 KNN accuracy=0.936
k=21 variance kept=0.90 mean pixel error=0.90 KNN accuracy=0.963
k=40 variance kept=0.99 mean pixel error=0.27 KNN accuracy=0.967
all 64 columns: KNN accuracy=0.967
```

Pixel values run from 0 to 16. With about a third of the columns, classification accuracy stayed practically the same. Let us look at one digit before and after compression:

```python
def show(image):
    return ["".join(" .:-=+*#@"[int(np.clip(v, 0, 16) / 2)] for v in row) for row in image.reshape(8, 8)]

small = {k: (lambda Z, V, mean, _: Z[0] @ V + mean)(*pca(X, k)) for k in (2, 10, 21)}
print("64 numbers   2          10         21")
for rows in zip(show(X[0]), *(show(small[k]) for k in small)):
    print("|" + "| |".join(rows) + "|")
```

```text
64 numbers   2          10         21
|  :*=   | |  :++.  | |  -**:  | |  :*=.. |
|  *#+#: | |  ++=-  | |  #+=+. | |  **+*: |
| .#. += | | .#:.-. | | .#. *: | | .#. *- |
| :*  == | | :*::=. | | :+  +- | | .+  =- |
| :=  == | | :=.:*: | | -+  +- | | :=  =- |
| :+  *- | | .=  *= | | :+  +: | | .+  +: |
| .#:+*  | |  +--#- | |  *=++  | |  #-=+  |
|  -*+   | |  :*#+. | |  -*+.  | |  :#+   |
```

Finally, an example of the danger: the most important direction for your question may have the least variance.

```python
rng = np.random.default_rng(0)
label = rng.integers(0, 2, 500)
data = np.column_stack([rng.normal(0, 10, 500), label + rng.normal(0, 0.1, 500)])
for k in (1, 2):
    score = cross_val_score(make_pipeline(PCA(k), KNeighborsClassifier(3)), data, label, cv=5).mean()
    print(f"components={k} accuracy={score:.2f}")
```

```text
components=1 accuracy=0.47
components=2 accuracy=0.97
```

The first component kept more than 99% of the variance and lost the answer entirely.

## Common mistakes

- **Forgetting to subtract the mean.** The first component then points at the centre of the data and not along its spread.
- **Mixing units without standardizing.** The column with large numbers takes over the first component.
- **Computing PCA on all data before splitting.** That is leakage, so put it inside a pipeline.
- **Reading components as real things.** They are mathematical mixes that may have no name.

## Exercises

**1.** The values in $S$ are 6, 3 and 2. What share of the variance does the first component hold?

<details>
<summary>Solution</summary>

$36 / (36 + 9 + 4) = 36/49 \approx 0.73$.

</details>

**2.** You compress 1,000 images of 64 numbers to 10 components. How many numbers do you store in total?

<details>
<summary>Solution</summary>

The descriptions take $1000 \times 10 = 10{,}000$, the directions $10 \times 64 = 640$ and the mean 64. The total is 10,704 instead of 64,000, about six times fewer.

</details>

**3.** If you standardize the two columns in the last example, does the answer survive with one component?

<details>
<summary>Solution</summary>

It is not guaranteed. The two columns now have about equal variance, so the first component is a mix of them determined by a small chance correlation. The right solution is to choose the number by validation.

</details>

## Summary

- PCA rotates the data to find the directions with the most spread.
- It is computed by subtracting the mean and then applying the SVD.
- A few components are often enough for drawing and for speed.
- Large variance is not always the information that matters.

## References

1. scikit-learn, [Decomposing signals in components](https://scikit-learn.org/stable/modules/decomposition.html)
2. Shlens (2014), [A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100)
3. Wattenberg et al. (2016), [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/10-pca.md) · [Previous: Clustering and k-means](../05-machine-learning/09-clustering.md) · [Next: Model selection and tuning](../05-machine-learning/11-model-selection.md)
<!-- /nav -->
