<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/06-network-from-scratch.md) · [Previous: Backpropagation step by step](../06-neural-networks/05-backpropagation.md) · [Next: Optimisers: from SGD to AdamW](../06-neural-networks/07-optimizers.md)
<!-- /nav -->

# A neural network without libraries

## What you will learn

- Building and training a complete network with NumPy alone.
- Recognising handwritten digits with high accuracy.
- Understanding epoch, batch and step in practice.

## The problem

You now have all the pieces separately: layer, activation, loss and backpropagation. Many people jump from here to a library, and the network stays a black box to them forever. In this lesson you assemble the pieces yourself in under fifty lines. After it PyTorch will not be magic. It will be a tool that shortens what you did by hand.

## An everyday example

A child is learning to read digits from cards. You show her 32 cards, she guesses, you correct her, and she adjusts her understanding a little: that is one **step** on a **batch** of 32. When every card has been shown once, she has finished an **epoch**. Then you shuffle the cards and start again, so that she learns the shapes and not the order.

## The idea in a picture

```mermaid
flowchart TB
    B["Random batch"] --> F["Forward"]
    F --> L["Loss"]
    L --> G["Backward"]
    G --> U["Update weights"]
    U --> B
    U -.->|"end of each epoch"| V["Measure on validation"]
```

## Explanation

**The design.** Each image is 8×8, so 64 numbers. One hidden layer of 64 ReLU neurons, then 10 outputs. The parameter count: $64 \times 64 + 64 + 64 \times 10 + 10 = 4{,}810$.

**The backward pass in five lines.** We start from the gradient of cross-entropy, the probabilities minus the answer, and call it $G_2$. Then:

1. The second layer's gradient: $H^\top G_2$, and the sum of $G_2$ over rows for the bias.
2. Pass the blame to the hidden layer: $G_1 = G_2 W_2^\top$.
3. Zero out whatever ReLU blocked.
4. The first layer's gradient: $X^\top G_1$, and the sum of $G_1$ for the bias.

**Why small batches?** The gradient from 32 examples is a rough estimate of the true one, but it is about forty times cheaper than the gradient of 1,300 examples and allows forty updates per epoch instead of one. Its slight noise sometimes helps escape bad spots. This is SGD, stochastic gradient descent.

**Before training, check the gradient.** Compare your hand-written gradients with small differences on a few weights. One minute here saves a day of confusion, because a wrong gradient gives no error message, only a model that learns badly.

## Try it in code

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X = X / 16                                            # pixels from 0 to 1
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=300, random_state=0, stratify=y)
X_train, X_valid, y_train, y_valid = train_test_split(X_rest, y_rest, test_size=200, random_state=0, stratify=y_rest)

def init(sizes, seed=0):
    rng = np.random.default_rng(seed)
    n, h, k = sizes
    return {"W1": rng.normal(0, np.sqrt(2 / n), (n, h)), "b1": np.zeros(h),
            "W2": rng.normal(0, np.sqrt(1 / h), (h, k)), "b2": np.zeros(k)}

def forward(p, X):
    H = np.maximum(0, X @ p["W1"] + p["b1"])
    return H, H @ p["W2"] + p["b2"]

def loss_and_gradients(p, X, y):
    H, Z = forward(p, X)
    Z = Z - Z.max(axis=1, keepdims=True)
    P = np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = -np.log(P[rows, y]).mean()
    G2 = P.copy(); G2[rows, y] -= 1; G2 /= len(y)
    G1 = (G2 @ p["W2"].T) * (H > 0)
    return loss, {"W1": X.T @ G1, "b1": G1.sum(axis=0), "W2": H.T @ G2, "b2": G2.sum(axis=0)}

p = init((64, 64, 10))
loss, grads = loss_and_gradients(p, X_train[:50], y_train[:50])
worst = 0
for name, index in [("W1", (20, 3)), ("b1", (5,)), ("W2", (7, 2)), ("b2", (4,))]:
    old = p[name][index]
    sides = []
    for shift in (1e-5, -1e-5):
        p[name][index] = old + shift
        sides.append(loss_and_gradients(p, X_train[:50], y_train[:50])[0])
    p[name][index] = old
    worst = max(worst, abs((sides[0] - sides[1]) / 2e-5 - grads[name][index]))
print(f"first loss={loss:.2f} (ln 10 = {np.log(10):.2f}) gradient check passed: {worst < 1e-7}")
```

```text
first loss=2.39 (ln 10 = 2.30) gradient check passed: True
```

The loss started near $\ln 10$ and the gradients are correct. Now the training loop:

```python
def accuracy(p, X, y):
    return (forward(p, X)[1].argmax(axis=1) == y).mean()

rng = np.random.default_rng(0)
batch, rate = 32, 0.3
for epoch in range(1, 41):
    order = rng.permutation(len(X_train))
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        loss, grads = loss_and_gradients(p, X_train[rows], y_train[rows])
        for name in p:
            p[name] -= rate * grads[name]
    if epoch in (1, 2, 5, 10, 40):
        train_loss = loss_and_gradients(p, X_train, y_train)[0]
        print(f"epoch={epoch:2} loss={train_loss:.4f} train={accuracy(p, X_train, y_train):.3f} valid={accuracy(p, X_valid, y_valid):.3f}")
print(f"test, once: {accuracy(p, X_test, y_test):.3f}")
```

```text
epoch= 1 loss=0.5444 train=0.893 valid=0.895
epoch= 2 loss=0.3097 train=0.918 valid=0.905
epoch= 5 loss=0.1531 train=0.968 valid=0.950
epoch=10 loss=0.0860 train=0.981 valid=0.965
epoch=40 loss=0.0158 train=0.999 valid=0.985
test, once: 0.973
```

You have written a network that reads handwriting without any deep learning library. Let us look at an example it got wrong:

```python
said = forward(p, X_test)[1].argmax(axis=1)
wrong = np.flatnonzero(said != y_test)
i = wrong[0]
print(f"{len(wrong)} mistakes in {len(y_test)}. First one: said {said[i]}, truth {y_test[i]}")
for row in X_test[i].reshape(8, 8):
    print("".join(" .:-=+*#@"[int(v * 8)] for v in row))
```

```text
8 mistakes in 300. First one: said 8, truth 1
   #+
 .#@*
.@@@:
 +##
  =@
  -@
   #:
   **
```

## Common mistakes

- **Forgetting to shuffle each epoch.** If data is sorted by class, the network swings between classes.
- **Starting all weights at zero.** All neurons are identical and stay identical.
- **Measuring the test every epoch and picking the best.** Use validation for that.
- **Feeding pixels from 0 to 255 without dividing.** The suitable rate becomes tiny.

## Exercises

**1.** With 1,297 training examples and a batch size of 32, how many steps are in an epoch, and in 40 epochs?

<details>
<summary>Solution</summary>

$\lceil 1297/32 \rceil = 41$ steps, the last one smaller. In 40 epochs, 1,640.

</details>

**2.** Change the hidden layer's size to 4 and then 256. What do you expect?

<details>
<summary>Solution</summary>

With 4, accuracy drops because the capacity is not enough for ten classes. With 256 it improves slightly or stays the same, because the problem is small, while parameters grow fourfold.

</details>

**3.** Remove `* (H > 0)` from the backward pass and run the gradient check. What happens?

<details>
<summary>Solution</summary>

The check fails for `W1` and `b1`, although training might still run, badly and with no message. This is exactly why the check exists.

</details>

## Summary

- The training loop: batch, forward, loss, backward, update.
- Check the gradient before training.
- An epoch is one pass over all data, and a step is one update.
- A simple network with a few thousand parameters can read handwriting.

## References

1. Nielsen, [Neural Networks and Deep Learning, chapter 1](http://neuralnetworksanddeeplearning.com/chap1.html)
2. scikit-learn, [The digits dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#digits-dataset)
3. Stanford CS231n, [Neural Networks case study](https://cs231n.github.io/neural-networks-case-study/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/06-network-from-scratch.md) · [Previous: Backpropagation step by step](../06-neural-networks/05-backpropagation.md) · [Next: Optimisers: from SGD to AdamW](../06-neural-networks/07-optimizers.md)
<!-- /nav -->
