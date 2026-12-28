<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/09-distributions-and-statistics.md) · [Previous: Probability](../03-mathematics/08-probability.md) · [Next: Logarithms and softmax](../03-mathematics/10-logs-and-softmax.md)
<!-- /nav -->

# Distributions and statistics

## What you will learn

- Describing a set of numbers by its centre and spread.
- The normal distribution, and why it appears everywhere.
- Answering the question: is my new model really better, or just lucky?

## The problem

Your old model has 84% accuracy and the new one 86%. Do you release the new one? If the test has 50 examples, the difference is a single example and may vanish tomorrow with others. Many "improvements" announced by beginners, and by some researchers, are only chance. Statistics gives you a way to know how much to trust your number.

## An everyday example

Tasting soup: one spoonful tells you about the whole pot, provided you stir first. The spoonful is the **sample** and the pot is the **population**. If you do not stir, you may get all the salt or none, which is a **biased** sample. If the spoonful is a tiny drop, it is not enough to judge. The size of the sample and how you take it matter more than the size of the pot.

## The idea in a picture

```mermaid
flowchart TB
    P["Population: all possible cases"] -->|"random draw"| S["Sample: the test data"]
    S --> E["Estimate: accuracy 86%"]
    E --> C["Confidence range: 74% to 93%"]
    C -.->|"what we conclude about"| P
```

## Explanation

**The centre.** The mean is the sum divided by the count, and outliers affect it. The median is the middle value after sorting, and outliers barely touch it. If the two differ a lot, the distribution is skewed, so report both.

**The spread.** The variance is the average squared distance from the mean, and the standard deviation $\sigma$ is its square root, in the same unit as the data:

$$\sigma = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (x_i - \mu)^2}$$

When you estimate the deviation from a **sample**, you divide by $n-1$ instead of $n$, because the sample's mean is closer to its own points than the true mean is, which makes the result slightly too small. The difference matters only for small samples.

**A distribution** describes the possible values and how likely each one is. You will meet these four:

| Distribution | Example | In machine learning |
|---|---|---|
| Uniform | rolling a die | shuffling data |
| Bernoulli | yes or no | binary classification, dropout |
| Categorical | choosing among classes | the next word |
| Normal | people's heights | initial weights, diffusion models |

**The normal distribution** is the bell curve, set by two numbers: the mean and the deviation. About 68% of values lie within one deviation of the mean, and about 95% within two. It is so common because of the **central limit theorem**: the average of many independent values approaches a normal distribution, even if the values themselves do not follow one.

**The standard error** measures how much the **mean** itself wobbles from one sample to another, and equals $\sigma / \sqrt{n}$. The square root hurts: to halve the uncertainty you need four times the data.

**A confidence interval.** Instead of "the accuracy is 86%", say "86%, with a 95% confidence interval from 74% to 93%". The precise meaning: if you repeated the experiment many times and computed the interval each time, about 95% of those intervals would contain the true value.

## Try it in code

```python
import numpy as np

rng = np.random.default_rng(0)
dice = rng.integers(1, 7, size=(10_000, 30))           # 10,000 experiments of 30 throws
means = dice.mean(axis=1)
print(f"one throw : mean={dice.mean():.2f} std={dice.std():.2f}")
print(f"mean of 30: mean={means.mean():.2f} std={means.std():.2f} theory={dice.std() / 30 ** 0.5:.2f}")
within = np.abs(means - means.mean()) < means.std()
print(f"within one std: {within.mean():.2f}")
```

```text
one throw : mean=3.50 std=1.71
mean of 30: mean=3.50 std=0.31 theory=0.31
within one std: 0.68
```

A single throw is not normal at all, yet the average of 30 throws follows a bell curve, and its deviation matches the theory. Now the important question: is the new model better? We use the **bootstrap**: we redraw samples from our own results thousands of times to see how much the difference wobbles:

```python
def compare(n, old_accuracy=0.84, new_accuracy=0.86):
    old = np.arange(n) < round(old_accuracy * n)         # right or wrong for each example
    new = np.arange(n)[::-1] < round(new_accuracy * n)
    picks = rng.integers(0, n, size=(2000, n))           # the same examples for both models
    gain = new[picks].mean(axis=1) - old[picks].mean(axis=1)
    low, high = np.percentile(gain, [2.5, 97.5])
    print(f"n={n:5} gain={new.mean() - old.mean():+.3f} range=[{low:+.3f}, {high:+.3f}] convincing={low > 0}")

for n in (50, 500, 5000):
    compare(n)
```

```text
n=   50 gain=+0.020 range=[-0.140, +0.180] convincing=False
n=  500 gain=+0.020 range=[-0.028, +0.070] convincing=False
n= 5000 gain=+0.020 range=[+0.004, +0.035] convincing=True
```

The same 2% difference is not convincing with 50 examples or with 500, but it is with 5,000. The number alone is not enough, so always ask: on how many examples? Note that we assumed the worst case, where the two models fail on different examples. If they fail on nearly the same ones, fewer examples are enough.

## Common mistakes

- **Announcing an improvement from one run.** Change the random seed at least three times, and report the mean and deviation.
- **Trying 20 settings and publishing the best on the test data.** The best of 20 random attempts looks good by chance. Choose on validation data.
- **Mixing up standard deviation and standard error.** The first is the spread of the data, the second your doubt about the mean.
- **Thinking correlation is causation.** Ice cream sales and drownings rise together, and the cause is summer.

## Exercises

**1.** Compute the mean, median and standard deviation (over $n$) of 2, 4, 4, 4, 5, 5, 7, 9.

<details>
<summary>Solution</summary>

The mean is $40/8 = 5$ and the median $(4+5)/2 = 4.5$. The squared distances are 9+1+1+1+0+0+4+16 = 32, so the variance is 4 and the deviation 2.

</details>

**2.** Your standard error is 0.04 with 100 examples. How many do you need to reach 0.01?

<details>
<summary>Solution</summary>

1,600. We want it 4 times smaller, so we need $4^2 = 16$ times the data.

</details>

**3.** You trained with three seeds and got 86.1, 82.3 and 87.0, while the old model gave 84.9, 85.2 and 84.7. Which do you choose?

<details>
<summary>Solution</summary>

The means are 85.1 and 84.9, and the gap is much smaller than the new model's wobble. There is no evidence that it is better, and it is less stable. Run more seeds or keep the old one.

</details>

## Summary

- Describe data by its centre and its spread together.
- The average of many values roughly follows a bell curve.
- Doubt shrinks with the square root of the number of examples.
- Do not announce an improvement without the number of examples and a confidence interval.

## References

1. Seeing Theory, [Probability Distributions](https://seeing-theory.brown.edu/probability-distributions/index.html)
2. Dror et al. (2018), [The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing](https://doi.org/10.18653/v1/P18-1128)
3. NumPy, [Random sampling](https://numpy.org/doc/stable/reference/random/index.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/09-distributions-and-statistics.md) · [Previous: Probability](../03-mathematics/08-probability.md) · [Next: Logarithms and softmax](../03-mathematics/10-logs-and-softmax.md)
<!-- /nav -->
