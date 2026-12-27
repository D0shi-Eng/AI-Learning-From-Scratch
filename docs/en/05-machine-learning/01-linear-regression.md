<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/01-linear-regression.md) · [Previous: Building a reproducible data pipeline](../04-data/07-pipelines.md) · [Next: Logistic regression and classification](../05-machine-learning/02-logistic-regression.md)
<!-- /nav -->

# Linear regression

## What you will learn

- Building your first complete machine learning model and understanding every number in it.
- Training it in two ways: with a direct formula and with gradient descent.
- Reading the weights without drawing wrong conclusions.

## The problem

You have the prices of homes that were sold, with their area and number of rooms, and want to estimate the price of a new one. You could look at a similar home and guess. But you want a method that uses all the homes together and tells you how much each metre adds to the price. Linear regression is the simplest answer, and it is still used daily in economics, medicine and engineering.

## An everyday example

A phone bill: a fixed fee, plus a price per minute, plus a price per gigabyte. If you have 12 old bills and nobody told you the prices, you can work them out: find the three numbers that explain all the bills with the least error. That is exactly what linear regression does.

## The idea in a picture

```mermaid
flowchart LR
    A["Area"] -->|"× w₁"| S(("+"))
    R["Rooms"] -->|"× w₂"| S
    B["bias b"] --> S
    S --> P["Predicted price"]
    P --> E["Error = predicted - real"]
    E -.->|"adjust the weights"| S
```

## Explanation

**The model** is a weighted sum: $\hat{y} = w_1 x_1 + w_2 x_2 + b$. Each weight says how much the prediction changes when its feature increases by 1 **while the other features stay fixed**. That last phrase matters a lot.

**The loss** is the mean squared error you wrote in the functions lesson. We want the weights that make it as small as possible.

**Method one: a direct solution.** The loss here is a bowl with a single bottom, and we can compute its exact position from the condition "the gradient is zero". `np.linalg.lstsq` does this in one step. It is possible because the model is linear, and there is no such solution for neural networks.

**Method two: gradient descent.** We start at zero and step towards the bottom. It is slower here, but it is the only practical way once models grow. We learn it on a problem whose solution we know, so we can verify it.

**How do we judge the result?** We use two measures. **Mean absolute error** is in the same unit as the price, so it is easy to explain. **The coefficient $R^2$** compares the model with the simplest alternative, always predicting the mean: 1 is perfect, 0 is useless, and a negative value is worse than the mean.

**Always start with a baseline.** Before any model, compute the error of a naive prediction. If you do not beat it, the model has no value however complex it is.

**Limits of linear regression.** It assumes a constant effect: metre 20 adds as much as metre 500. Outliers affect it because of the squaring. And if two features are strongly related, such as area and rooms, their weights may look strange even though the predictions are good.

## Work it out by hand

Three points: $(1, 3)$, $(2, 5)$ and $(3, 7)$. The slope is $(7-3)/(3-1) = 2$ and the bias is $3 - 2 \times 1 = 1$. Check the middle one: $2 \times 2 + 1 = 5$. All errors are zero, so no line is better. In reality points do not lie on one line, so we look for the least error instead of zero.

## Try it in code

```python
import numpy as np

rng = np.random.default_rng(0)
area = rng.uniform(60, 300, 200)
rooms = np.clip((area / 45).round() + rng.integers(-1, 2, 200), 1, None)
price = 4.0 * area + 25 * rooms + 50 + rng.normal(0, 40, 200)      # the true rule, in thousands

X = np.column_stack([area, rooms])
train, test = slice(0, 150), slice(150, None)
mean, std = X[train].mean(axis=0), X[train].std(axis=0)
Z = np.column_stack([(X - mean) / std, np.ones(200)])              # the column of ones is the bias

exact = np.linalg.lstsq(Z[train], price[train])[0]

w = np.zeros(3)
for step in range(500):
    error = Z[train] @ w - price[train]
    w -= 0.1 * 2 * Z[train].T @ error / 150
print("direct :", exact.round(2))
print("descent:", w.round(2))

def report(name, predicted):
    e = predicted - price[test]
    r2 = 1 - (e ** 2).sum() / ((price[test] - price[test].mean()) ** 2).sum()
    print(f"{name:9} mean absolute error={np.abs(e).mean():6.1f} R2={r2:.3f}")

report("baseline", np.full(50, price[train].mean()))
report("model", Z[test] @ w)
print("per metre:", round(w[0] / std[0], 2), "per room:", round(w[1] / std[1], 1))
```

```text
direct : [290.64  40.87 914.43]
descent: [290.64  40.87 914.43]
baseline  mean absolute error= 291.4 R2=-0.000
model     mean absolute error=  30.4 R2=0.985
per metre: 4.04 per room: 22.0
```

The two methods reached the same weights, and the model beat the baseline by a wide margin. The price per metre came close to the true value of 4. Compare the price per room with its true value of 25: its estimate is less stable, because rooms and area grow together, which makes their effects hard to separate.

## Common mistakes

- **Reading a weight as a cause.** A positive weight for the number of fire engines does not mean they cause fires.
- **Comparing weights of features on different scales.** Compare them only after standardizing.
- **Predicting outside the range.** The model never saw a 2,000-metre home.
- **Forgetting the baseline.** An error of 40 thousand may be excellent or poor, depending on what you compare it with.

## Exercises

**1.** A model: price = 3 × area + 20 × rooms + 100. Compute the price of a home of 150 metres with 4 rooms. How much does the price rise if you add a room without changing the area?

<details>
<summary>Solution</summary>

$450 + 80 + 100 = 630$. It rises by 20, the weight of rooms.

</details>

**2.** What does $R^2 = -0.3$ on test data mean?

<details>
<summary>Solution</summary>

The model is worse than always predicting the mean. It probably memorised the training data, or the test data differs from it, or there is a processing error.

</details>

**3.** Remove the standardization from the code and use `X` directly with the same rate. What happens, and why?

<details>
<summary>Solution</summary>

The weights explode and `nan` appears, because areas in the hundreds make the gradient huge. You would need a tiny rate, and then learning the bias becomes extremely slow.

</details>

## Summary

- Linear regression is a weighted sum that minimises squared error.
- It has a direct solution, and gradient descent reaches the same one.
- A weight is an effect with the rest fixed, and not proof of cause.
- Always compare with a baseline.

## References

1. scikit-learn, [Linear Models](https://scikit-learn.org/stable/modules/linear_model.html)
2. James et al., [An Introduction to Statistical Learning](https://www.statlearning.com/)
3. NumPy, [numpy.linalg.lstsq](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/01-linear-regression.md) · [Previous: Building a reproducible data pipeline](../04-data/07-pipelines.md) · [Next: Logistic regression and classification](../05-machine-learning/02-logistic-regression.md)
<!-- /nav -->
