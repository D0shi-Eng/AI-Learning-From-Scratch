<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/07-gradient-descent.md) · [Previous: Gradients and the chain rule](../03-mathematics/06-gradients-and-chain-rule.md) · [Next: Probability](../03-mathematics/08-probability.md)
<!-- /nav -->

# Gradient descent

## What you will learn

- The algorithm that trains almost every modern model, in four lines.
- Choosing a learning rate, and recognising a wrong one from the loss.
- The difference between full-batch and mini-batch gradients.

## The problem

The gradient tells you the direction but not how far to walk. Take steps that are too small and you need days. Take steps that are too large and you jump over the bottom and land somewhere higher. This single number, the learning rate, is one of the most common reasons training fails.

## An everyday example

You are on a mountain in thick fog and want to reach the valley. You can see only your feet. You feel the ground, find which way it slopes, take a step, and feel again. You will never know whether there is a deeper valley elsewhere, but you will go down. This is all that training a huge language model does, with one difference: the mountain has billions of directions instead of two.

## The idea in a picture

```mermaid
flowchart TD
    A["Start with random weights"] --> B["Compute the loss"]
    B --> C["Compute the gradient"]
    C --> D["w = w - rate × gradient"]
    D --> E{"Has improvement stopped?"}
    E -->|"no"| B
    E -->|"yes"| F["Training is done"]
```

## Explanation

**The rule.** For every weight in the model, at every step:

$$w_{\text{new}} = w_{\text{old}} - \eta \cdot \frac{\partial L}{\partial w}$$

The symbol $\eta$ (eta) is the **learning rate**. Notice that the step shrinks on its own as we approach the bottom, because the gradient itself shrinks. This is why a fixed rate can reach the bottom in simple problems.

**How do you know the rate is wrong?** Look at the loss curve:

| Shape of the loss | Likely cause | What to do |
|---|---|---|
| falls very slowly | rate too small | multiply it by 3 or 10 |
| falls fast, then settles | about right | carry on |
| bounces without settling | rate slightly too large | divide it by 3 |
| explodes or becomes `nan` | rate far too large | divide it by 10 |

**How many examples do we use to compute the gradient?** There are three choices. The **full batch** uses all the data at every step: its direction is accurate, but it is slow. **Stochastic (SGD)** uses one example: fast but jumpy. **Mini-batches** use 32 examples or more. They are what people use in practice, because they make good use of the graphics card and give a direction that is good enough. In daily use people say SGD and mean mini-batches.

**Do we get stuck in a local minimum?** In a one-dimensional drawing the worry seems reasonable. In millions of dimensions, most flat points are thought to be **saddle points**: a bottom in one direction and a peak in another, so a way down remains. The noise in mini-batches helps to leave them.

**Optimizers** such as Adam add two ideas to this rule: a memory of the previous direction and a different step for each weight. We will study them in the neural networks module, and the basic rule stays the same.

## Work it out by hand

We descend $L(w) = (w-5)^2$ from $w=1$ with rate 0.25. The derivative is $2(w-5)$:

| Step | $w$ | Gradient | New $w$ |
|---|---|---|---|
| 1 | 1 | $-8$ | $1 + 2 = 3$ |
| 2 | 3 | $-4$ | $3 + 1 = 4$ |
| 3 | 4 | $-2$ | $4 + 0.5 = 4.5$ |

Each step covers half of the remaining distance to 5.

## Try it in code

First we try four rates on the same problem:

```python
def descend(rate, steps=20, w=1.0):
    for _ in range(steps):
        w -= rate * 2 * (w - 5)
    return w

print("by hand:", descend(0.25, steps=3))
for rate in (0.001, 0.25, 0.95, 1.1):
    w = descend(rate)
    print(f"rate={rate:<6} w={w:9.3f} loss={(w - 5) ** 2:.3f}")
```

```text
by hand: 4.5
rate=0.001  w=    1.157 loss=14.769
rate=0.25   w=    5.000 loss=0.000
rate=0.95   w=    4.514 loss=0.236
rate=1.1    w= -148.350 loss=23516.345
```

The rate 0.001 barely moved, 0.25 arrived, 0.95 jumps from side to side and closes in slowly, and 1.1 gets further away at every step. Now a real problem: fitting a line to noisy points with mini-batches:

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, 200)
y = 3 * x + 2 + rng.normal(0, 0.1, 200)      # the true rule: 3 and 2

w = b = 0.0
for epoch in range(1, 21):
    order = rng.permutation(200)
    for start in range(0, 200, 20):
        i = order[start:start + 20]
        error = w * x[i] + b - y[i]
        w -= 0.1 * 2 * np.mean(error * x[i])
        b -= 0.1 * 2 * np.mean(error)
    if epoch in (1, 5, 20):
        print(f"epoch={epoch:2} loss={np.mean((w * x + b - y) ** 2):.4f} w={w:.2f} b={b:.2f}")
```

```text
epoch= 1 loss=0.6705 w=1.70 b=1.86
epoch= 5 loss=0.0118 w=2.93 b=2.00
epoch=20 loss=0.0104 w=2.99 b=2.00
```

We reached nearly the true values. The loss did not reach zero but about 0.01, which is the noise we added ($0.1^2$). No good model can go much below that without memorising the noise itself.

## Common mistakes

- **Adding the gradient instead of subtracting it.** The loss rises from the first step.
- **Inputs on very different scales.** One rate cannot suit a column in thousands and a column in fractions. Standardize first.
- **Changing the rate and the batch size together.** Change one thing per experiment.
- **Judging training by one step.** Batch loss is jumpy, so look at the average.

## Exercises

**1.** Continue the hand-worked table for two more steps. When does $w$ reach exactly 5?

<details>
<summary>Solution</summary>

4.75 and then 4.875. In theory it never arrives, because it covers half the distance each time, but the difference soon becomes negligible.

</details>

**2.** At which rate do we reach the bottom of this function in a single step?

<details>
<summary>Solution</summary>

0.5, because $w - 0.5 \times 2(w-5) = 5$ from any starting point. This is a property of simple quadratic functions, and real models are not like that.

</details>

**3.** You have 60,000 examples and a batch size of 64. How many updates per epoch, compared with the full batch?

<details>
<summary>Solution</summary>

$\lceil 60000/64 \rceil = 938$ updates against one, for about the same amount of computation. This is why mini-batches progress much faster.

</details>

## Summary

- At every step: the weight minus the rate times the gradient.
- The shape of the loss curve tells you whether the rate is right.
- Mini-batches are the practical choice.
- The loss falls below the noise level only by memorising.

## References

1. Ruder (2016), [An overview of gradient descent optimization algorithms](https://arxiv.org/abs/1609.04747)
2. Dauphin et al. (2014), [Identifying and attacking the saddle point problem in high-dimensional non-convex optimization](https://arxiv.org/abs/1406.2572)
3. Goodfellow, Bengio, Courville, [Deep Learning, chapter 8](https://www.deeplearningbook.org/contents/optimization.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/07-gradient-descent.md) · [Previous: Gradients and the chain rule](../03-mathematics/06-gradients-and-chain-rule.md) · [Next: Probability](../03-mathematics/08-probability.md)
<!-- /nav -->
