<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/07-optimizers.md) · [Previous: A neural network without libraries](../06-neural-networks/06-network-from-scratch.md) · [Next: Initialisation and normalisation](../06-neural-networks/08-initialisation-and-normalisation.md)
<!-- /nav -->

# Optimisers: from SGD to AdamW

## What you will learn

- Why plain gradient descent is sometimes not enough.
- Writing momentum, RMSProp and Adam from scratch.
- Scheduling the learning rate: warmup and decay.

## The problem

Your network trains, but it crawls in one direction and oscillates in another. Raise the learning rate and it diverges, lower it and it never arrives. The trouble is that one rate does not suit every weight. The answer is not more patience but an optimizer that remembers what happened in earlier steps.

## An everyday example

A ball rolls through a long, narrow valley with steep walls and an almost flat floor. Someone walking step by step along the steepest slope jumps from wall to wall and barely moves towards the exit. A heavy ball has momentum: opposite pushes from the walls cancel, and the repeated gentle push towards the exit accumulates. That is momentum.

## The idea in a picture

```mermaid
flowchart LR
    G["Gradient"] --> M["Average direction m"]
    G --> V["Average square v"]
    M --> S["m / √v"]
    V --> S
    S --> W["A step suited to each weight"]
```

## Explanation

**SGD** subtracts the gradient times the rate: $w \leftarrow w - \eta g$. It is simple, and with momentum still excellent for image networks.

**Momentum** keeps a velocity $m$ that accumulates past gradients while slowly forgetting: $m \leftarrow \beta m + g$, then $w \leftarrow w - \eta m$. The usual value is $\beta = 0.9$. If the gradient keeps one direction, the velocity reaches ten times its size.

**RMSProp** treats another problem: it keeps an average of the **squared** gradient for each weight and divides by its root. A weight with huge gradients takes smaller steps, and one with tiny gradients takes larger steps.

**Adam** combines the two ideas:

$$m \leftarrow \beta_1 m + (1-\beta_1) g \qquad v \leftarrow \beta_2 v + (1-\beta_2) g^2$$

$$w \leftarrow w - \eta \, \frac{\hat m}{\sqrt{\hat v} + \epsilon}$$

$m$ and $v$ start at zero, so they are far too small in the first steps. We therefore correct them: $\hat m = m / (1 - \beta_1^t)$, and likewise $\hat v$. The usual values are $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\epsilon = 10^{-8}$.

**AdamW** separates weight decay from the gradient: it subtracts a small share of the weight directly instead of adding it to the loss. It is a very common choice for training transformers.

**Scheduling the rate.** Large steps help at the start and small ones at the end. A common schedule: a **warmup** in which the rate climbs from zero over the first steps, then a **cosine decay** towards zero. Warmup helps because Adam's first estimates are unreliable and the weights are still random.

**Which value do you start with?** For Adam try 0.001 or 0.0003 first. For SGD with momentum try 0.1 and then 0.01. Then search in factors of about three: 0.0003, 0.001, 0.003. The learning rate is the first and most important setting to tune.

## Work it out by hand

Adam's first step: $g = 50$ with $\eta = 0.001$. We get $m = 5$ and $v = 2.5$, and after correction $\hat m = 50$ and $\hat v = 2500$, so the step is $0.001 \times 50/50 = 0.001$. Had $g$ been 0.02, the step would still be 0.001! The size of the first step equals the rate, whatever the size of the gradient.

## Try it in code

A narrow valley: the loss is $\frac{1}{2}(x^2 + 100y^2)$, so one direction is a hundred times steeper.

```python
import numpy as np

def sgd(w, g, s, t, rate):
    return w - rate * g

def momentum(w, g, s, t, rate, beta=0.9):
    s["m"] = beta * s.get("m", 0) + g
    return w - rate * s["m"]

def rmsprop(w, g, s, t, rate, beta=0.99, eps=1e-8):
    s["v"] = beta * s.get("v", 0) + (1 - beta) * g ** 2
    return w - rate * g / (np.sqrt(s["v"]) + eps)

def adam(w, g, s, t, rate, b1=0.9, b2=0.999, eps=1e-8):
    s["m"] = b1 * s.get("m", 0) + (1 - b1) * g
    s["v"] = b2 * s.get("v", 0) + (1 - b2) * g ** 2
    m, v = s["m"] / (1 - b1 ** t), s["v"] / (1 - b2 ** t)
    return w - rate * m / (np.sqrt(v) + eps)

print("Adam first step:", [round(float(-adam(0.0, g, {}, 1, 0.001)), 6) for g in (50.0, 0.02)])

steep = np.array([1.0, 100.0])
def run(step, rate, n=100):
    w, s = np.array([10.0, 1.0]), {}
    for t in range(1, n + 1):
        w = step(w, steep * w, s, t, rate)
    return 0.5 * (steep * w ** 2).sum()

for step, rate in [(sgd, 0.021), (sgd, 0.019), (momentum, 0.019), (rmsprop, 0.1), (adam, 0.3)]:
    print(f"{step.__name__:8} rate={rate:<5} loss after 100 steps={run(step, rate):.2e}")
```

```text
Adam first step: [0.001, 0.001]
sgd      rate=0.021 loss after 100 steps=9.50e+09
sgd      rate=0.019 loss after 100 steps=1.08e+00
momentum rate=0.019 loss after 100 steps=2.70e-03
rmsprop  rate=0.1   loss after 100 steps=6.98e-03
adam     rate=0.3   loss after 100 steps=1.45e-03
```

With SGD a rate of 0.021 diverges and 0.019 crawls, with almost no room between them. At the same rate momentum went much further. Now a real network, giving each optimizer the best of several rates so that the comparison is fair:

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X_train, X_valid, y_train, y_valid = train_test_split(X / 16, y, test_size=400, random_state=0, stratify=y)

def train(step, rate, steps=200, seed=0):
    rng = np.random.default_rng(seed)
    p = [rng.normal(0, np.sqrt(2 / 64), (64, 64)), np.zeros(64), rng.normal(0, 0.125, (64, 10)), np.zeros(10)]
    states = [{} for _ in p]
    def output(X):
        H = np.maximum(0, X @ p[0] + p[1])
        return H, H @ p[2] + p[3]
    def probabilities(Z):
        Z = Z - Z.max(axis=1, keepdims=True)
        return np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)
    for t in range(1, steps + 1):
        rows = rng.integers(0, len(X_train), 32)
        H, Z = output(X_train[rows])
        G2 = probabilities(Z); G2[np.arange(32), y_train[rows]] -= 1; G2 /= 32
        G1 = (G2 @ p[2].T) * (H > 0)
        grads = [X_train[rows].T @ G1, G1.sum(axis=0), H.T @ G2, G2.sum(axis=0)]
        p[:] = [step(w, g, s, t, rate) for w, g, s in zip(p, grads, states)]
    P = probabilities(output(X_valid)[1])
    return -np.log(P[np.arange(len(y_valid)), y_valid] + 1e-12).mean()

grid = {sgd: (0.3, 1.0, 3.0), momentum: (0.03, 0.1, 0.3), rmsprop: (0.003, 0.01, 0.03), adam: (0.003, 0.01, 0.03)}
for step, rates in grid.items():
    results = {r: np.mean([train(step, r, seed=s) for s in range(3)]) for r in rates}
    best = min(results, key=results.get)
    print(f"{step.__name__:8} best rate={best:<5} validation loss={results[best]:.3f}   all: {[round(float(v), 3) for v in results.values()]}")
```

```text
sgd      best rate=1.0   validation loss=0.146   all: [0.193, 0.146, 2.325]
momentum best rate=0.1   validation loss=0.154   all: [0.201, 0.154, 0.263]
rmsprop  best rate=0.01  validation loss=0.140   all: [0.174, 0.14, 0.149]
adam     best rate=0.01  validation loss=0.148   all: [0.225, 0.148, 0.162]
```

Notice that after tuning the differences are much smaller than those between a good and a bad rate for the same optimizer. Finally, the schedule:

```python
def schedule(step, total=1000, warmup=100, top=0.001):
    if step < warmup:
        return top * (step + 1) / warmup
    return top * 0.5 * (1 + np.cos(np.pi * (step - warmup) / (total - warmup)))

print([f"{s}: {schedule(s):.5f}" for s in (0, 50, 100, 550, 999)])
```

```text
['0: 0.00001', '50: 0.00051', '100: 0.00100', '550: 0.00050', '999: 0.00000']
```

## Common mistakes

- **Comparing optimizers at the same rate.** Each has a completely different range.
- **Forgetting the optimizer's state when saving and resuming.** Adam starts from zero and the loss jumps.
- **Applying weight decay to biases and normalisation parameters.** They are usually excluded.
- **Looking for a magic optimizer before tuning the rate.**

## Exercises

**1.** The gradient is constant at 1 with $\beta = 0.9$. What is $m$ after two steps, and what value does it approach?

<details>
<summary>Solution</summary>

1 and then 1.9, approaching $1/(1-0.9) = 10$.

</details>

**2.** How many extra numbers does Adam store for a model with a billion parameters?

<details>
<summary>Solution</summary>

Two billion: $m$ and $v$ for each parameter. In `float32` that is eight gigabytes on top of the weights and gradients.

</details>

**3.** Why does SGD diverge in the valley when the rate exceeds 0.02?

<details>
<summary>Solution</summary>

The update in the steep direction is $y \leftarrow y(1 - 100\eta)$. For $\eta > 0.02$ the factor falls below $-1$, so the value grows at every step.

</details>

## Summary

- Momentum accumulates the steady direction and cancels oscillation.
- RMSProp and Adam give each weight a suitable step.
- The learning rate matters more than the optimizer's name.
- Warmup followed by decay is a common, effective schedule.

## References

1. Kingma, Ba (2014), [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
2. Loshchilov, Hutter (2017), [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
3. Goh (2017), [Why Momentum Really Works](https://distill.pub/2017/momentum/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/07-optimizers.md) · [Previous: A neural network without libraries](../06-neural-networks/06-network-from-scratch.md) · [Next: Initialisation and normalisation](../06-neural-networks/08-initialisation-and-normalisation.md)
<!-- /nav -->
