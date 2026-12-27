<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/02-logistic-regression.md) · [Previous: Linear regression](../05-machine-learning/01-linear-regression.md) · [Next: Metrics: beyond accuracy](../05-machine-learning/03-metrics.md)
<!-- /nav -->

# Logistic regression and classification

## What you will learn

- Turning a linear model into a classifier that gives a probability.
- Understanding the decision threshold, and when to move it from 0.5.
- Training the classifier from scratch and comparing it with a library.

## The problem

You want to know whether a message is spam. The answer is yes or no, not a number like a price. Linear regression might give you 1.7 or $-0.4$, and a probability above 1 or below 0 is meaningless. You also want to know the confidence: a message that is 99% spam is deleted, while one at 55% is shown to a person.

## An everyday example

An admissions panel adds up points for an applicant: experience raises the total, and arriving late lowers it. The total can be any number. The panel then converts it into a "chance of admission" between 0 and 100%. Going from 0 to 5 points changes the chance a lot, but between 50 and 55 the applicant is in either way. The conversion is not a straight line. It is a curve that flattens at both ends.

## The idea in a picture

```mermaid
flowchart LR
    X["Features"] --> Z["Weighted sum z"]
    Z --> S["sigmoid"]
    S --> P["Probability 0 to 1"]
    P --> T{"Above the threshold?"}
    T -->|"yes"| A["Spam"]
    T -->|"no"| B["Not spam"]
```

## Explanation

**The idea has two steps.** We compute $z = w \cdot x + b$ as in linear regression, then pass it through the sigmoid function:

$$p = \sigma(z) = \frac{1}{1 + e^{-z}}$$

When $z = 0$ the probability is 0.5. As it grows it approaches 1, and as it falls it approaches 0. It is a special case of softmax with two classes. Despite the word "regression" in its name, it is a **classification** model.

**The loss** is cross-entropy for two classes. If the correct answer is 1 the loss is $-\log p$, and if it is 0 the loss is $-\log(1-p)$:

$$L = -\big[y \log p + (1-y) \log(1-p)\big]$$

Why not use squared error? Because a model that is confident in a wrong answer gets a very small gradient from it, and so learns slowly at the very moment it should learn fast. With cross-entropy the gradient is simple and strong: **the probability minus the answer**, times the input.

**The threshold.** The value 0.5 is not a law. It depends on what each mistake costs:

| Case | Worse mistake | Threshold |
|---|---|---|
| Screening for a serious disease | missing an ill person | low, such as 0.1 |
| Deleting spam | deleting an important message | high, such as 0.95 |

**The geometry.** The points with probability 0.5 are those where $w \cdot x + b = 0$, which is a straight line. So logistic regression separates with a single line. It cannot separate intertwined shapes without new features, as we did with the circle.

**The weights** can be read: raising a feature by 1 multiplies the **odds**, $p/(1-p)$, by $e^{w}$. This is why it is popular in medicine, where a decision needs an explanation.

## Try it in code

We train it from scratch on real tumour data, then compare it with scikit-learn:

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y                                     # make 1 mean malignant
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
mean, std = X_train.mean(axis=0), X_train.std(axis=0)
X_train, X_test = (X_train - mean) / std, (X_test - mean) / std

def probability(X, w, b):
    return 1 / (1 + np.exp(-(X @ w + b)))

w, b = np.zeros(X_train.shape[1]), 0.0
for step in range(1001):
    p = probability(X_train, w, b)
    if step in (0, 100, 1000):
        z = X_train @ w + b
        loss = np.mean(np.logaddexp(0, z) - y_train * z)      # the same loss, without log(0)
        print(f"step={step:4} loss={loss:.4f}")
    w -= 0.1 * X_train.T @ (p - y_train) / len(y_train)
    b -= 0.1 * np.mean(p - y_train)

p = probability(X_test, w, b)
library = LogisticRegression(max_iter=1000).fit(X_train, y_train)
print(f"baseline={max(y_test.mean(), 1 - y_test.mean()):.3f} ours={((p > 0.5) == y_test).mean():.3f} library={library.score(X_test, y_test):.3f}")
```

```text
step=   0 loss=0.6931
step= 100 loss=0.0963
step=1000 loss=0.0516
baseline=0.626 ours=0.953 library=0.953
```

Had we written the formula literally with `np.log(1 - p)`, `nan` would appear after some hundreds of steps, because the probability becomes exactly 1 for some examples. The form used here is algebraically equal and safe.

The loss started at $\ln 2 \approx 0.693$, as you would expect from a model that knows nothing about two classes. Now the effect of the threshold:

```python
for threshold in (0.05, 0.5, 0.95):
    said = p > threshold
    missed = int((~said & (y_test == 1)).sum())
    alarms = int((said & (y_test == 0)).sum())
    print(f"threshold={threshold:<5} missed tumours={missed} false alarms={alarms}")
```

```text
threshold=0.05  missed tumours=1 false alarms=20
threshold=0.5   missed tumours=3 false alarms=5
threshold=0.95  missed tumours=8 false alarms=0
```

No threshold removes both kinds of mistake. Choosing it is a decision about consequences and not about mathematics. This example is for learning only and must not be used for diagnosis.

## Common mistakes

- **Using 0.5 without thinking** when data is unbalanced or mistakes differ in cost.
- **Choosing the threshold on test data.** Choose it on validation data.
- **Computing `log(0)`** when a probability becomes exactly zero. Libraries handle this internally.
- **Thinking high accuracy means honest probabilities.** We study calibration in the evaluation module.

## Exercises

**1.** With $w = 2$ and $b = -4$, what is the probability at $x = 2$ and at $x = 3$?

<details>
<summary>Solution</summary>

At 2, $z = 0$ and the probability is 0.5. At 3, $z = 2$ and the probability is $1/(1+e^{-2}) \approx 0.88$.

</details>

**2.** The correct answer is 1 and the model said 0.01. Compare the gradient at $z$: cross-entropy gives $p - y$, and squared error gives $2(p-y)p(1-p)$.

<details>
<summary>Solution</summary>

The first is $-0.99$ and the second about $-0.0196$, fifty times smaller. With squared error, a terrible mistake teaches the model almost nothing.

</details>

**3.** The weight of "number of links" is 0.7. By how much do the odds multiply with two more links?

<details>
<summary>Solution</summary>

$e^{0.7 \times 2} = e^{1.4} \approx 4.06$ times.

</details>

## Summary

- A weighted sum followed by a sigmoid gives a probability.
- The gradient is the probability minus the answer, times the input.
- The threshold is a decision that depends on what each mistake costs.
- The model separates with a straight line, and its weights can be interpreted.

## References

1. scikit-learn, [Logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
2. Google, [Machine Learning Crash Course: Logistic regression](https://developers.google.com/machine-learning/crash-course/logistic-regression)
3. James et al., [An Introduction to Statistical Learning](https://www.statlearning.com/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/02-logistic-regression.md) · [Previous: Linear regression](../05-machine-learning/01-linear-regression.md) · [Next: Metrics: beyond accuracy](../05-machine-learning/03-metrics.md)
<!-- /nav -->
