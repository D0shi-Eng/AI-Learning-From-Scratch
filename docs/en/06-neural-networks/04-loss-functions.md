<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/04-loss-functions.md) · [Previous: Layers and the forward pass](../06-neural-networks/03-layers-and-forward-pass.md) · [Next: Backpropagation step by step](../06-neural-networks/05-backpropagation.md)
<!-- /nav -->

# Loss functions

## What you will learn

- What "error" means mathematically and how it steers training.
- Choosing the right loss function for the task.
- Writing cross-entropy in a way that does not blow up.

## The problem

A network cannot improve something that has not been written as a number. Tell it "be better" and nothing happens. The loss function turns the wish into one number, and all of training is an attempt to lower it. Choose the wrong number and the model will faithfully lower it, giving you a model that is excellent at the wrong thing.

## An everyday example

You are learning archery. A coach who says only "hit" or "miss" does not tell you which way to correct. A coach who says "five centimetres to the right" lets you improve with every shot. That is why we do not train on **accuracy** directly: it is the first coach. We need a smooth loss that changes a little with every small change.

## The idea in a picture

```mermaid
flowchart TD
    Q{"What do you predict?"} -->|"a number"| M["MSE / MAE / Huber"]
    Q -->|"yes or no"| B["Binary cross-entropy"]
    Q -->|"one of several classes"| C["Softmax + cross-entropy"]
    Q -->|"several labels at once"| L["Binary cross-entropy per label"]
```

## Explanation

**For continuous numbers:**

- **MSE** (mean squared error) punishes large errors heavily, and with it the model learns to predict the **mean**.
- **MAE** (mean absolute error) is little affected by outliers, and with it the model learns to predict the **median**.
- **Huber** acts like MSE near zero and like MAE far from it. It is a practical compromise.

**For classes: cross-entropy.** The model outputs a raw number per class, called a **logit**. Softmax turns them into probabilities, and we take the negative logarithm of the correct class's probability:

$$L = -\log \frac{e^{z_{\text{correct}}}}{\sum_j e^{z_j}}$$

If the correct class gets a probability of 0.9, the loss is 0.105. If it gets 0.01, the loss is 4.6. Confident mistakes are very expensive.

Its gradient with respect to the logits is beautifully simple: **the probabilities minus the correct answer**. No logarithms and no division. You will use it two lessons from now.

**The numerical trick.** Computing $e^{1000}$ gives `inf`. So we subtract the largest number from all of them before the exponential, and compute the logarithm of softmax directly instead of the probability and then its logarithm. Libraries do this internally, which is why they ask for logits and not probabilities.

**A free check.** Before training the model knows nothing, so it spreads probability almost evenly over $k$ classes and the loss should be near $\ln k$. For ten classes: 2.30. If it starts at 15, there is a problem with the initialisation or the code.

**Loss and metric are two things.** We train on cross-entropy because it has a gradient, and judge by accuracy or F1 because people understand them. Validation loss may rise while accuracy stays the same: this means the model has become more confident in its mistakes.

## Work it out by hand

The logits are $(2, 1, 0)$ and the correct class is the first. $e^2 \approx 7.39$, $e^1 \approx 2.72$ and $e^0 = 1$, summing to 11.11. The first probability is $7.39/11.11 \approx 0.665$, and the loss is $-\ln 0.665 \approx 0.408$. The gradient is $(0.665 - 1,\ 0.245,\ 0.090) = (-0.335,\ 0.245,\ 0.090)$. It sums to zero: it raises the correct one and lowers the rest.

## Try it in code

```python
import numpy as np

def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

def cross_entropy(z, target):
    logp = log_softmax(z)
    rows = np.arange(len(target))
    gradient = np.exp(logp)
    gradient[rows, target] -= 1
    return -logp[rows, target].mean(), gradient / len(target)

loss, gradient = cross_entropy(np.array([[2.0, 1, 0]]), np.array([0]))
print(f"by hand: loss={loss:.3f} gradient={gradient.round(3)}")

rng = np.random.default_rng(0)
z, target = rng.normal(size=(4, 10)), rng.integers(0, 10, 4)
_, gradient = cross_entropy(z, target)
nudged = z.copy(); nudged[1, 3] += 1e-6
print("gradient check:", np.isclose((cross_entropy(nudged, target)[0] - cross_entropy(z, target)[0]) / 1e-6, gradient[1, 3], atol=1e-5))

print("huge logits:", cross_entropy(np.array([[1000.0, 0.0]]), np.array([1]))[0])
print(f"knows nothing: {cross_entropy(np.zeros((1, 10)), np.array([3]))[0]:.3f}  ln(10)={np.log(10):.3f}")
```

```text
by hand: loss=0.408 gradient=[[-0.335  0.245  0.09 ]]
gradient check: True
huge logits: 1000.0
knows nothing: 2.303  ln(10)=2.303
```

Now the effect of an outlier: which single number minimises each loss on these salaries?

```python
salaries = np.array([5.0, 6, 6, 7, 8, 100])
guesses = np.linspace(0, 100, 10_001)
errors = guesses[:, None] - salaries
huber = np.where(np.abs(errors) < 1, 0.5 * errors ** 2, np.abs(errors) - 0.5)
for name, losses in [("MSE", errors ** 2), ("MAE", np.abs(errors)), ("Huber", huber)]:
    total = losses.mean(axis=1)
    best = guesses[np.isclose(total, total.min(), rtol=1e-9)]
    print(f"{name:5} best guess from {best.min():.2f} to {best.max():.2f}")
```

```text
MSE   best guess from 22.00 to 22.00
MAE   best guess from 6.00 to 7.00
Huber best guess from 6.67 to 6.67
```

One salary dragged the MSE guess to 22, a number that resembles nobody. MAE and Huber stayed near most people.

## Common mistakes

- **Passing probabilities to a function that expects logits.** Softmax is applied twice and learning slows.
- **Using MSE for classification.** The gradient weakens when the model is wrong and confident.
- **Using softmax when more than one label may be right.** Use a sigmoid per label.
- **Summing the loss instead of averaging** and then changing the batch size without changing the learning rate.

## Exercises

**1.** Two models give the correct class probabilities of 0.5 and 0.25. Compute both losses and their difference.

<details>
<summary>Solution</summary>

0.693 and 1.386, a difference of 0.693. Every halving adds $\ln 2$.

</details>

**2.** A language model has a vocabulary of 50,000. What loss do you expect before training?

<details>
<summary>Solution</summary>

$\ln 50000 \approx 10.82$.

</details>

**3.** An article may be both "sport" and "economy". Which output layer and which loss?

<details>
<summary>Solution</summary>

One independent output per label with a sigmoid, binary cross-entropy for each, and then the average.

</details>

## Summary

- The loss is a smooth number that steers training.
- MSE, MAE and Huber are for numbers, and cross-entropy is for classes.
- The gradient of cross-entropy is the probabilities minus the answer.
- The loss should start near $\ln k$.

## References

1. PyTorch, [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
2. Goodfellow et al., [Deep Learning, chapter 6](https://www.deeplearningbook.org/contents/mlp.html)
3. Stanford CS231n, [Linear classification: Softmax classifier](https://cs231n.github.io/linear-classify/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/04-loss-functions.md) · [Previous: Layers and the forward pass](../06-neural-networks/03-layers-and-forward-pass.md) · [Next: Backpropagation step by step](../06-neural-networks/05-backpropagation.md)
<!-- /nav -->
