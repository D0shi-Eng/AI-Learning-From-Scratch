<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/04-overfitting.md) · [Previous: Metrics: beyond accuracy](../05-machine-learning/03-metrics.md) · [Next: KNN and Naive Bayes](../05-machine-learning/05-knn-and-naive-bayes.md)
<!-- /nav -->

# Overfitting and regularisation

## What you will learn

- Watching memorisation happen in numbers and understanding its cause.
- The balance between a weak model and one that memorises.
- Using regularisation to restrain a model.

## The problem

Your model gets every training example right and fails on the first new one. You make it bigger, training improves and testing gets worse. This seems odd: how can a more powerful model be worse? Because your data contains two things: a real pattern that repeats and noise peculiar to these examples. A powerful, unrestrained model learns both.

## An everyday example

A tailor is making a garment. With one rough measurement it fits nobody: that is **underfitting**. If it is shaped to the body exactly as the person sits, with every fold, it fits that moment only and tears when they stand up: that is **overfitting**. A good garment follows the general shape and leaves room to move.

## The idea in a picture

```mermaid
flowchart TB
    U["Too simple<br/>bad train, bad test"] --> G["About right<br/>good train, good test"]
    G --> O["Too complex<br/>excellent train, bad test"]
    O -.->|"regularise or add data"| G
```

## Explanation

**The diagnosis** comes from two numbers, the training error and the validation error:

| Training | Validation | Diagnosis | Treatment |
|---|---|---|---|
| high | high | underfitting | larger model, better features, longer training |
| low | high | overfitting | more data, regularisation, smaller model |
| low | low | good | test once, then release |

**Bias and variance.** Retrain on different samples and a simple model makes the same mistake every time: it has high **bias**. A complex model gives a different shape every time: it has high **variance**. We look for the lowest total of the two.

**Regularisation** adds to the loss a price for large weights:

$$L = \text{error} + \lambda \sum_i w_i^2$$

Why are large weights a problem? To pass through every noisy point, the curve must bend sharply, and sharp bends need huge weights that cancel one another. Once they carry a price, the model prefers the smoother curve unless the evidence is strong.

- **L2 (Ridge):** the square of the weights. It shrinks them all without removing any. In networks it is called weight decay, with small differences you will meet later.
- **L1 (Lasso):** the absolute value. It makes some weights exactly zero, and so selects features.
- **Early stopping**, which you wrote in the conditions lesson, is also regularisation.

$\lambda$ is a **hyperparameter**: the model does not learn it from training, you choose it on validation. At zero there is no restraint, and if it is huge the model becomes a flat line.

**Data is the strongest cure.** Noise is random, so with more examples it cancels out and the pattern remains. A model that memorises 15 points may be excellent with 1,500.

**A note on huge models.** In deep networks the error has sometimes been seen to rise and then fall again as size grows, a phenomenon called double descent [2]. The practical rule has not changed: validation data decides, not the number of weights.

## Try it in code

We learn a wave from 15 noisy points, using polynomials of degree 1, 3 and 14:

```python
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(1)
def sample(n):
    x = rng.uniform(-1, 1, n)
    return x[:, None], np.sin(3 * x) + rng.normal(0, 0.2, n)

x_train, y_train = sample(15)
x_valid, y_valid = sample(1000)

def fit(degree, model, x=x_train, y=y_train):
    pipe = make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), model).fit(x, y)
    error = lambda a, b: np.mean((pipe.predict(a) - b) ** 2)
    return error(x, y), error(x_valid, y_valid), np.abs(pipe[-1].coef_).max()

for degree in (1, 3, 14):
    print("degree={:2} train={:.3f} valid={:.3g} largest weight={:.3g}".format(degree, *fit(degree, LinearRegression())))
print("noise level:", round(0.2 ** 2, 2))
```

```text
degree= 1 train=0.127 valid=0.221 largest weight=0.586
degree= 3 train=0.020 valid=0.0798 largest weight=1.34
degree=14 train=0.003 valid=1.41e+04 largest weight=2.11e+03
noise level: 0.04
```

Degree 14 passed through every point, its error on new data is enormous, and its weights are huge. Now we keep the same degree 14 and treat it in two ways:

```python
for strength in (1e-4, 1e-2, 1, 100):
    print("ridge {:<6} train={:.3f} valid={:.3f}".format(strength, *fit(14, Ridge(strength))[:2]))

x_big, y_big = sample(1500)
print("1500 points  train={:.3f} valid={:.3f}".format(*fit(14, LinearRegression(), x_big, y_big)[:2]))
```

```text
ridge 0.0001 train=0.008 valid=3.515
ridge 0.01   train=0.012 valid=0.131
ridge 1      train=0.046 valid=0.149
ridge 100    train=0.346 valid=0.463
1500 points  train=0.040 valid=0.043
```

A light restraint rescued the model, and a heavy one crippled it. With 1,500 points it was cured without any restraint, and its error approached the noise level of 0.04, the best possible.

## Common mistakes

- **Judging by the training error.** A training error of zero is a question mark, not a success.
- **Treating underfitting with regularisation.** It makes the problem worse. Diagnose first.
- **Regularising without standardizing.** It punishes features by their units and not by their importance.
- **Choosing $\lambda$ on test data.**

## Exercises

**1.** Training error is 0.30, validation 0.31, and humans make 0.05. What is the diagnosis?

<details>
<summary>Solution</summary>

Underfitting. The gap between training and validation is small, and both are far from what is possible. We need a stronger model or better features.

</details>

**2.** Two weight pairs give the same prediction: (10, −9) and (0.5, 0.5). Which does L2 prefer? Compute the price.

<details>
<summary>Solution</summary>

The first costs $100 + 81 = 181$ and the second $0.25 + 0.25 = 0.5$. It clearly prefers the second.

</details>

**3.** Your model overfits. You can double the data with a week of work or try regularisation in an hour. Where do you start?

<details>
<summary>Solution</summary>

With regularisation, because it is cheap. Then train on half of your current data and compare: if validation improves a lot from half to all, more data is worth the week.

</details>

## Summary

- Overfitting is learning the noise, and it shows in the gap between training and validation.
- Diagnose before you treat.
- Regularisation puts a price on large weights.
- More data is the strongest cure for overfitting.

## References

1. scikit-learn, [Underfitting vs. Overfitting](https://scikit-learn.org/stable/auto_examples/model_selection/plot_underfitting_overfitting.html)
2. Nakkiran et al. (2019), [Deep Double Descent: Where Bigger Models and More Data Hurt](https://arxiv.org/abs/1912.02292)
3. James et al., [An Introduction to Statistical Learning](https://www.statlearning.com/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/04-overfitting.md) · [Previous: Metrics: beyond accuracy](../05-machine-learning/03-metrics.md) · [Next: KNN and Naive Bayes](../05-machine-learning/05-knn-and-naive-bayes.md)
<!-- /nav -->
