<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/08-svm.md) · [Previous: Random forests and boosting](../05-machine-learning/07-random-forest-and-boosting.md) · [Next: Clustering and k-means](../05-machine-learning/09-clustering.md)
<!-- /nav -->

# Support vector machines

## What you will learn

- The idea of a margin: why not all separating lines are equal.
- The kernel trick, which draws curved boundaries.
- The meaning of the settings C and gamma and what each does.

## The problem

You have two groups of points with a gap between them. Infinitely many lines separate them without any error. Some almost touch a point from one group, so a new point nearby would be misclassified. Which line is safest? And what do we do if one group surrounds the other like a ring?

## An everyday example

You are planning a road between two villages. You could run it against the houses of one, but it is better to make it as wide as possible, with the centre line equally far from the nearest house on each side. Notice that distant houses do not affect the road at all. The nearest two or three decide it. Those houses are the **support vectors**.

## The idea in a picture

```mermaid
flowchart TB
    A["Points mixed in 2 dimensions"] -->|"kernel"| B["Higher space"]
    B --> C["Straight separator with widest margin"]
    C -->|"back to 2 dimensions"| D["A curved boundary"]
```

## Explanation

**The widest margin.** An SVM looks for the line that makes the distance to the nearest points as large as possible. The margin's width is $2 / \|w\|$, so widening it is the same as shrinking the weights. Remember the regularisation lesson: small weights mean a simpler model, and here they follow naturally from the goal itself.

**The soft margin.** In reality the groups overlap. We allow some points inside the margin or on the wrong side, at a price set by **C**. A large value punishes every mistake heavily, so the margin narrows and the model may memorise. A small value is tolerant, so the margin widens and the model gets simpler.

The loss here is called **hinge**: $\max(0, 1 - y \cdot z)$ with $y$ equal to 1 or $-1$. A correct point far from the margin has zero loss and does not affect the solution. That is why the model depends on the support vectors alone.

**The kernel trick.** In the feature engineering lesson we added $x^2 + y^2$ and the circle became separable by a line. A kernel does this automatically: an SVM needs only the **dot product** between points, so we replace it with a function that gives the dot product in a much larger space without computing its coordinates. The best known is the RBF kernel:

$$K(a, b) = e^{-\gamma \|a - b\|^2}$$

This function measures similarity: 1 for identical points, approaching 0 as they move apart. The setting **gamma** decides how far each point's influence reaches. A large value makes each point affect only what is right next to it, giving a wiggly boundary that memorises. A small value gives a smooth one.

**When do you use it today?** When there are hundreds or a few thousand examples with standardized numeric features. With hundreds of thousands, kernel training becomes very slow, because it compares pairs of points. The ideas live on: margins and pairwise similarity appear in modern embedding models.

## Work it out by hand

Two points on a line: $x = 1$ of class $-1$ and $x = 5$ of class $+1$. The best boundary is in the middle, at 3. We want $z = -1$ at the first and $z = +1$ at the second: $w = 0.5$ and $b = -1.5$. The margin's width is $2/0.5 = 4$, the distance between the two points.

## Try it in code

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

two = SVC(kernel="linear", C=1e6).fit([[1.0], [5.0]], [-1, 1])
print("by hand check: w={:.2f} b={:.2f}".format(two.coef_[0, 0], two.intercept_[0]))

rng = np.random.default_rng(0)
X = np.vstack([rng.normal(-2, 1, (100, 2)), rng.normal(2, 1, (100, 2))])
y = np.repeat([0, 1], 100)
model = SVC(kernel="linear").fit(X, y)
only = SVC(kernel="linear").fit(X[model.support_], y[model.support_])     # drop every other point
print("support vectors:", len(model.support_), "of", len(X), " same line without the rest:", np.allclose(model.coef_, only.coef_, atol=1e-2))
```

```text
by hand check: w=0.50 b=-1.50
support vectors: 5 of 200  same line without the rest: True
```

We threw away most of the data and the line stayed the same, just like the houses far from the road. Now two intertwined shapes like crescent moons:

```python
X, y = make_moons(600, noise=0.25, random_state=0)
def check(name, model):
    r = cross_validate(make_pipeline(StandardScaler(), model), X, y, cv=5, return_train_score=True)
    print(f"{name:14} train={r['train_score'].mean():.3f} validation={r['test_score'].mean():.3f}")

check("linear", SVC(kernel="linear"))
for gamma in (0.01, 1, 100):
    check(f"rbf gamma={gamma}", SVC(gamma=gamma))
```

```text
linear         train=0.877 validation=0.880
rbf gamma=0.01 train=0.867 validation=0.872
rbf gamma=1    train=0.948 validation=0.943
rbf gamma=100  train=0.980 validation=0.905
```

## Common mistakes

- **Forgetting to standardize.** Distance is everything in this model.
- **Tuning C alone and leaving gamma.** The two are linked, so search both together on a logarithmic scale: 0.01, 0.1, 1, 10.
- **Treating its outputs as probabilities.** The output is a distance from the boundary, and turning it into a probability needs calibration.
- **Using a kernel with half a million examples.** Use a linear model or trees.

## Exercises

**1.** A point of class $+1$ has $z = 0.4$. What is its hinge loss, and is it classified correctly?

<details>
<summary>Solution</summary>

$1 - 0.4 = 0.6$. It is classified correctly because $z$ is positive, but it lies inside the margin and so pays a price.

</details>

**2.** Compute the RBF kernel for two points 2 apart, with gamma 1 and then 0.1.

<details>
<summary>Solution</summary>

$e^{-4} \approx 0.018$ and then $e^{-0.4} \approx 0.67$. With the small gamma the points are still "neighbours".

</details>

**3.** In the last experiment, which gamma shows overfitting, and how do you know?

<details>
<summary>Solution</summary>

The value 100: the highest training score with a drop in validation. The gap between the two numbers is the sign.

</details>

## Summary

- An SVM chooses the separator with the widest margin.
- The support vectors alone determine it.
- A kernel gives curved boundaries by computing pairwise similarity.
- C sets the tolerance, and gamma sets the reach of influence.

## References

1. scikit-learn, [Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html)
2. Cortes, Vapnik (1995), [Support-vector networks](https://doi.org/10.1007/BF00994018)
3. scikit-learn, [RBF SVM parameters](https://scikit-learn.org/stable/auto_examples/svm/plot_rbf_parameters.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/08-svm.md) · [Previous: Random forests and boosting](../05-machine-learning/07-random-forest-and-boosting.md) · [Next: Clustering and k-means](../05-machine-learning/09-clustering.md)
<!-- /nav -->
