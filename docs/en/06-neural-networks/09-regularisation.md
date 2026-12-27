<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/09-regularisation.md) · [Previous: Initialisation and normalisation](../06-neural-networks/08-initialisation-and-normalisation.md) · [Next: Debugging training that does not work](../06-neural-networks/10-debugging-training.md)
<!-- /nav -->

# Dropout and other ways to stop memorising

## What you will learn

- Tools against memorising in networks: dropout, weight decay and data augmentation.
- Writing dropout correctly for training and for inference.
- Choosing the right tool instead of adding them all.

## The problem

Your network has 50,000 parameters and you have only 200 images. It can memorise every image pixel by pixel, and it will, because that is the easiest road to zero loss. You met the idea of regularisation with polynomials, and neural networks have further tools of their own. What matters is knowing when each helps and when it hurts.

## An everyday example

A football team depends on one star. When the star is absent, the team collapses. So the coach sends half of the players off at random in every practice. Nobody can rely on a particular teammate, so each player learns to be useful alone. In the real match everyone plays. That is exactly **dropout**.

## The idea in a picture

```mermaid
flowchart LR
    subgraph T["Training"]
        A["h1"] --> O["output"]
        B["h2 ✗"] -.- O
        C["h3"] --> O
        D["h4 ✗"] -.- O
    end
    subgraph I["Inference"]
        A2["h1"] --> P["output"]
        B2["h2"] --> P
        C2["h3"] --> P
        D2["h4"] --> P
    end
```

## Explanation

**Dropout** zeroes each neuron with probability $p$ at every training step. To keep the scale of the signal, we divide the rest by $1-p$ during training, then do nothing at inference. This form is called inverted dropout, and libraries use it. Typical values lie between 0.1 and 0.5.

**Weight decay** shrinks every weight by a tiny fraction at each step, so only weights that the data keeps supporting stay large. Common values with AdamW are 0.01 to 0.1.

**Data augmentation** makes new examples from existing ones through changes that **do not change the answer**: shifting an image, cropping it, changing the lighting, flipping it horizontally. Mind the meaning: a flipped cat is still a cat, but a 6 turned upside down becomes a 9. Augmentation is often the strongest tool, because it adds real knowledge about the problem.

**Early stopping** is almost free: watch validation and keep the best version.

**Label smoothing** asks the model for 0.9 on the correct class instead of 1.0 and spreads the rest, which reduces overconfidence.

**A practical order:** first more data or augmentation. Then early stopping. Then weight decay. Then dropout if a gap remains. Add one tool at a time and measure its effect.

**When do you not need them?** When there is no gap between training and validation. A huge language model that sees each text about once has little chance to memorise it, so many are trained without dropout. When fine-tuning on little data it becomes useful again.

## Work it out by hand

Four neurons hold $(2, 4, 6, 8)$ with $p = 0.5$ and the mask $(1, 0, 1, 0)$. After zeroing and dividing by 0.5: $(4, 0, 12, 0)$. The sum is 16 instead of 20. With another mask, $(0, 1, 0, 1)$, it is 24. Averaged over all masks it is 20, the original sum.

## Try it in code

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def dropout(h, p, rng):
    return h * (rng.random(h.shape) >= p) / (1 - p)

rng = np.random.default_rng(0)
h = np.array([2.0, 4, 6, 8])
print("one mask:", dropout(h, 0.5, rng), " average of 100,000:", np.mean([dropout(h, 0.5, rng) for _ in range(100_000)], axis=0).round(1))
```

```text
one mask: [4. 0. 0. 0.]  average of 100,000: [2. 4. 6. 8.]
```

Now only 200 training images and a large network, comparing the tools. Each result is the average of five seeds:

```python
X, y = load_digits(return_X_y=True)
X_train, X_valid, y_train, y_valid = train_test_split(X / 16, y, train_size=200, random_state=0, stratify=y)

def shift(images, rng):
    moved = np.zeros((len(images), 10, 10))
    moved[:, 1:9, 1:9] = images.reshape(-1, 8, 8)
    dy, dx = rng.integers(0, 3, (2, len(images)))                # shift by at most one pixel
    return np.stack([m[r:r + 8, c:c + 8] for m, r, c in zip(moved, dy, dx)]).reshape(-1, 64)

def train(seed, p_drop=0.0, decay=0.0, augment=False, steps=1500, rate=0.2, hidden=256):
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, np.sqrt(2 / 64), (64, hidden)), np.zeros(hidden)
    W2, b2 = rng.normal(0, np.sqrt(1 / hidden), (hidden, 10)), np.zeros(10)
    for _ in range(steps):
        rows = rng.integers(0, 200, 32)
        x = shift(X_train[rows], rng) if augment else X_train[rows]
        H = np.maximum(0, x @ W1 + b1)
        kept = dropout(np.ones_like(H), p_drop, rng)
        D = H * kept
        Z = D @ W2 + b2
        P = np.exp(Z - Z.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(32), y_train[rows]] -= 1; P /= 32
        G = (P @ W2.T) * kept * (H > 0)
        W2 -= rate * (D.T @ P + decay * W2); b2 -= rate * P.sum(axis=0)
        W1 -= rate * (x.T @ G + decay * W1); b1 -= rate * G.sum(axis=0)
    score = lambda X, y: ((np.maximum(0, X @ W1 + b1) @ W2 + b2).argmax(axis=1) == y).mean()
    return score(X_train, y_train), score(X_valid, y_valid)

for name, options in [("nothing", {}), ("weight decay", {"decay": 0.003}), ("dropout 0.5", {"p_drop": 0.5}), ("augmentation", {"augment": True})]:
    runs = np.array([train(seed, **options) for seed in range(5)])
    print(f"{name:13} train={runs[:, 0].mean():.3f} valid={runs[:, 1].mean():.3f} ± {runs[:, 1].std():.3f}")
```

```text
nothing       train=1.000 valid=0.931 ± 0.003
weight decay  train=1.000 valid=0.935 ± 0.002
dropout 0.5   train=1.000 valid=0.936 ± 0.001
augmentation  train=0.997 valid=0.930 ± 0.006
```

Training reached perfection in nearly every case, so it tells you nothing. Look at the validation column and the wobble after ±. Weight decay and dropout helped a little, by about half a percentage point. Augmentation did not help here, although it is among the strongest tools on other problems. Perhaps this is because these images are already centred, so shifting adds cases that validation never shows. That is why we measure and do not rely on reputation.

## Common mistakes

- **Leaving dropout on at inference.** The answer changes every time and accuracy falls. In PyTorch use `model.eval()`.
- **Forgetting to divide by $1-p$.**
- **Augmenting validation or test data.** We measure on real data.
- **Adding regularisation to a model that underfits.**

## Exercises

**1.** With $p = 0.2$, by how much are the surviving neurons multiplied?

<details>
<summary>Solution</summary>

$1/0.8 = 1.25$.

</details>

**2.** Which augmentation suits chest X-rays, and which suits photos of signs with writing?

<details>
<summary>Solution</summary>

For X-rays, a slight shift and mild contrast changes. A horizontal flip is dangerous, because the heart moves to the other side. For signs, lighting and a slight change of perspective but no flipping, because it mirrors the writing.

</details>

**3.** With dropout, the training loss is higher than the validation loss. Is that a bug?

<details>
<summary>Solution</summary>

Not necessarily. The training loss is computed with half of the network, and the validation loss with all of it. Measure training in evaluation mode to compare.

</details>

## Summary

- Dropout switches off random neurons during training only.
- Augmentation adds knowledge, provided it does not change the answer.
- Add one tool and measure its effect over several seeds.
- No regularisation without a gap between training and validation.

## References

1. Srivastava et al. (2014), [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://www.jmlr.org/papers/v15/srivastava14a.html)
2. Müller et al. (2019), [When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629)
3. Stanford CS231n, [Neural Networks Part 2: Setting up the Data and the Loss](https://cs231n.github.io/neural-networks-2/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/09-regularisation.md) · [Previous: Initialisation and normalisation](../06-neural-networks/08-initialisation-and-normalisation.md) · [Next: Debugging training that does not work](../06-neural-networks/10-debugging-training.md)
<!-- /nav -->
