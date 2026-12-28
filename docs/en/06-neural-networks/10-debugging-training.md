<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/10-debugging-training.md) · [Previous: Dropout and other ways to stop memorising](../06-neural-networks/09-regularisation.md) · [Next: Tensors](../07-pytorch/01-tensors.md)
<!-- /nav -->

# Debugging training that does not work

## What you will learn

- A fixed procedure for finding why training fails.
- Reading a loss curve the way a doctor reads a chart.
- Five checks that catch most mistakes before a long run.

## The problem

Neural networks fail **silently**. A bug in an ordinary program stops it with a message. Here you may swap labels, forget an activation or mix up rows, and training runs for hours and ends with a model at 71% instead of 94%. Nobody will tell you there is a bug. So you need a method and not a hunch.

## An everyday example

A car will not start. A good mechanic does not replace the engine first. They check the fuel, then the battery, then the spark: from the cheapest and most common to the most expensive. And they change one thing at a time, or they will never know what fixed it. This lesson is their checklist.

## The idea in a picture

```mermaid
flowchart TB
    A["Look at the data"] --> B["Does the loss start at ln k?"]
    B --> C["Can it memorise one batch?"]
    C -->|"no"| X["Bug in code or rate"]
    C -->|"yes"| D["Train on all data"]
    D --> E{"Gap between train and validation?"}
    E -->|"large"| F["Regularise or add data"]
    E -->|"small, both bad"| G["Stronger model"]
```

## Explanation

**The five checks, in order:**

1. **Look at what really enters the network.** Print a batch after all processing, right before the forward pass: shapes, range, and three examples with their answers. Many mistakes are in the data and not in the model.
2. **The first loss.** It should be near $\ln k$. If it is far higher, the initialisation or scale is wrong.
3. **Memorise one batch.** Train on just 10 to 30 examples, without regularisation, until the loss is almost zero. A network that cannot memorise twenty examples certainly has a bug.
4. **An empty input.** Train on zeros instead of data. If real performance is no better than that, the model is not using its input.
5. **The update ratio.** Divide the size of a weight's step by the size of the weight. A usual acceptable value is near 0.001. At 0.1 the rate is too large, and at 0.000001 nothing is learning.

**Reading the curve:**

| What you see | Likely cause |
|---|---|
| flat at $\ln k$ | tiny rate, broken gradient, or shuffled labels |
| falls, then jumps to `nan` | large rate, division by zero, or log of zero |
| swings wildly | large rate or small batch |
| a sawtooth every epoch | data is not shuffled |
| validation always better than training | Dropout, leakage, or easier validation |

**Finding the rate.** Start with a tiny rate, multiply it by a fixed number after every step, and record the loss. Choose a value several times smaller than the point where the loss starts to rise.

**Change one thing** per experiment, fix the seed, and write down what you changed and what happened. A lab notebook beats memory.

## Try it in code

We build a correct network, then plant four real, common bugs in it and see which check reveals each:

```python
import numpy as np
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = X / 16
X_train, y_train, X_valid, y_valid = X[:1300], y[:1300], X[1300:], y[1300:]

def train(X, y, steps, rate=0.3, bug=None, batch=32, seed=0):
    rng = np.random.default_rng(seed)
    scale = 10 if bug == "huge init" else 1
    W1, b1 = scale * rng.normal(0, np.sqrt(2 / 64), (64, 64)), np.zeros(64)
    W2, b2 = scale * rng.normal(0, 0.125, (64, 10)), np.zeros(10)
    first = None
    for _ in range(steps):
        rows = rng.integers(0, len(X), min(batch, len(X)))
        target = y[rng.permutation(rows)] if bug == "mixed labels" else y[rows]
        H = np.maximum(0, X[rows] @ W1 + b1)
        Z = H @ W2 + b2
        P = np.exp(Z - Z.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        n = np.arange(len(rows))
        loss = -np.log(P[n, target] + 1e-12).mean()
        first = loss if first is None else first
        G2 = P; G2[n, target] -= 1; G2 /= len(rows)
        G1 = (G2 @ W2.T) * (H > 0)
        step = -rate if bug == "wrong sign" else rate
        ratio = rate * np.abs(X[rows].T @ G1).mean() / np.abs(W1).mean()
        W2 -= step * H.T @ G2; b2 -= step * G2.sum(axis=0)
        W1 -= step * X[rows].T @ G1; b1 -= step * G1.sum(axis=0)
    predict = lambda X: (np.maximum(0, X @ W1 + b1) @ W2 + b2).argmax(axis=1)
    return first, loss, ratio, predict

print("data:", X.shape, "range", X.min(), X.max(), "labels", np.unique(y))
print(f"{'bug':13} {'first loss':>10} {'one batch':>10} {'full accuracy':>14}")
for bug in (None, "huge init", "mixed labels", "wrong sign", "tiny rate"):
    rate = 1e-5 if bug == "tiny rate" else 0.3
    first, memorised, _, _ = train(X_train[:20], y_train[:20], 500, rate, bug)
    _, _, _, predict = train(X_train, y_train, 1500, rate, bug)
    print(f"{str(bug):13} {first:10.2f} {memorised:10.4f} {(predict(X_valid) == y_valid).mean():14.3f}")
```

```text
data: (1797, 64) range 0.0 1.0 labels [0 1 2 3 4 5 6 7 8 9]
bug           first loss  one batch  full accuracy
None                2.41     0.0039          0.934
huge init          22.72     0.0000          0.877
mixed labels        2.36     2.2928          0.225
wrong sign          2.41    22.1048          0.099
tiny rate           2.41     2.3118          0.082
```

The first loss exposed the huge initialisation, and the one-batch check exposed the other three within moments. Note the most dangerous bug: the huge initialisation trained and gave a plausible accuracy, which you would have accepted without knowing the correct result.

Now the empty input, and the update ratio at three rates:

```python
_, _, _, predict = train(np.zeros_like(X_train), y_train, 500)
print(f"trained on zeros: accuracy={(predict(X_valid) == y_valid).mean():.3f}")
for rate in (0.0003, 0.3, 30):
    _, _, ratio, predict = train(X_train, y_train, 200, rate)
    print(f"rate={rate:<6} update ratio={ratio:.1e} learned: {(predict(X_valid) == y_valid).mean() > 0.5}")
```

```text
trained on zeros: accuracy=0.076
rate=0.0003 update ratio=9.6e-06 learned: False
rate=0.3    update ratio=5.2e-03 learned: True
rate=30     update ratio=0.0e+00 learned: False
```

At the smallest rate the model learns almost nothing. At the largest, the first steps killed every neuron, so the update ratio became zero and learning stopped. A ratio of zero is therefore also a warning sign.

## Common mistakes

- **Starting a long run without the one-batch check.**
- **Changing three things at once.** If the result improves you will not know why, and one gain may hide a loss.
- **Watching accuracy alone.** The loss reveals changes earlier.
- **Adding complexity to cure a bug.** A larger model does not repair shuffled labels.

## Exercises

**1.** A model with five classes starts at a loss of 1.61. Is that good?

<details>
<summary>Solution</summary>

Yes, $\ln 5 \approx 1.61$: it starts with no prior opinion, as it should.

</details>

**2.** The network memorises one batch, but the loss on all data is flat. What do you check?

<details>
<summary>Solution</summary>

The labels: they may match in the first twenty examples and be mixed up later. Then loading and shuffling, then the rate. The core code works.

</details>

**3.** A `nan` appeared at step 4,000. Write three steps to investigate.

<details>
<summary>Solution</summary>

Save the state just before and rerun that step. Find the first non-finite value: input, activation, loss or gradient. Then try a smaller rate or gradient clipping after knowing the source, not before.

</details>

## Summary

- Networks fail silently, so use a fixed procedure.
- Check the data, the first loss, one-batch memorising, the empty input and the update ratio.
- Read the curve before changing the model.
- Change one thing and write it down.

## References

1. Karpathy (2019), [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
2. Google, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)
3. Stanford CS231n, [Neural Networks Part 3: Learning and Evaluation](https://cs231n.github.io/neural-networks-3/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/10-debugging-training.md) · [Previous: Dropout and other ways to stop memorising](../06-neural-networks/09-regularisation.md) · [Next: Tensors](../07-pytorch/01-tensors.md)
<!-- /nav -->
