<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/03-layers-and-forward-pass.md) · [Previous: Activation functions](../06-neural-networks/02-activations.md) · [Next: Loss functions](../06-neural-networks/04-loss-functions.md)
<!-- /nav -->

# Layers and the forward pass

## What you will learn

- Grouping neurons into a layer written as one matrix product.
- Tracking matrix shapes from input to output.
- Computing the parameter count and memory of any network.

## The problem

You wrote one neuron with a `for` loop and it worked. Even a modest network has thousands of neurons, and thousands of images pass through it. Nested Python loops would take hours. We need to compute all neurons and all examples in one operation. And the most common error you will meet in deep learning is `shapes not aligned`. The cure is to know the shape of everything before you write it.

## An everyday example

A panel of five judges rates contestants. Each contestant has four scores: voice, performance, appearance and confidence. Every judge weighs the scores differently and gives one verdict. The five judges are a **layer**: all look at the same four scores, and five verdicts come out. Then a second panel looks at the five verdicts, not at the contestant, and decides the winner.

## The idea in a picture

```mermaid
flowchart TB
    X["Input<br/>(32, 784)"] -->|"W1: (784, 128)"| H["Hidden<br/>(32, 128)"]
    H -->|"W2: (128, 10)"| O["Output<br/>(32, 10)"]
    O --> S["Softmax<br/>(32, 10)"]
```

## Explanation

**A layer** is a group of neurons that see the same input. We put each neuron's weights in a column of a matrix $W$ and write the examples as rows of $X$:

$$Z = XW + b \qquad A = f(Z)$$

With 32 examples of 784 numbers each and 128 neurons, the shapes are $(32, 784) \times (784, 128) = (32, 128)$. The adjacent numbers must match, and then they disappear. The bias has shape $(128)$ and is added to every row by the broadcasting rule you know.

**Names you will hear:** the **input** layer is the data itself. **Hidden** layers lie between input and output. A layer in which every input connects to every neuron is called **dense**, fully connected or linear. A network made of them is an MLP. **Width** is the number of neurons in a layer, and **depth** is the number of layers.

**The forward pass** computes the output from the input, layer by layer. The result of each layer is the input of the next. There is no learning here, only computation. When you use a trained model, this is all that happens.

**What do layers learn?** Researchers studying image networks saw that the first layers pick up simple things such as edges, the next combine them into shapes, and the last into whole objects. Nobody programmed this. It emerged from training.

**The parameter count** of a layer taking $n$ and giving $m$ is $n \times m + m$. Always compute it before training, because it determines memory: each `float32` parameter takes 4 bytes. Training needs several times more, for gradients, optimizer state and intermediate values.

**Deep or wide?** The universal approximation theorem shows that one hidden layer, if wide enough, can approximate any continuous function on a bounded range. But the theorem does not say how many neurons you need, nor that training will find the weights. In practice, deep networks reach better results with fewer parameters on many tasks.

## Work it out by hand

The input is $x = (1, 2)$, with a layer of two ReLU neurons: the first has weights $(1, 1)$ and bias $-1$, the second weights $(1, -1)$ and bias 0.

- First: $1 + 2 - 1 = 2$, and ReLU gives 2.
- Second: $1 - 2 + 0 = -1$, and ReLU gives 0.
- An output with weights $(3, 5)$ and bias 1: $3 \times 2 + 5 \times 0 + 1 = 7$.

## Try it in code

```python
import time
import numpy as np

def relu(z):
    return np.maximum(0, z)

def forward(X, layers):
    for i, (W, b) in enumerate(layers):
        X = X @ W + b
        if i < len(layers) - 1:                # no activation after the output layer
            X = relu(X)
    return X

tiny = [(np.array([[1.0, 1], [1, -1]]), np.array([-1.0, 0])), (np.array([[3.0], [5]]), np.array([1.0]))]
print("by hand:", forward(np.array([[1.0, 2.0]]), tiny))

def build(sizes, rng):
    return [(rng.normal(0, 0.1, (n, m)), np.zeros(m)) for n, m in zip(sizes, sizes[1:])]

rng = np.random.default_rng(0)
net = build([784, 128, 10], rng)
X = rng.random((32, 784))
for i, (W, b) in enumerate(net, 1):
    print(f"layer {i}: W{W.shape} b{b.shape} parameters={W.size + b.size}")
total = sum(W.size + b.size for W, b in net)
print("output", forward(X, net).shape, "total", total, f"= {total * 4 / 1024:.0f} KB in float32")
```

```text
by hand: [[7.]]
layer 1: W(784, 128) b(128,) parameters=100480
layer 2: W(128, 10) b(10,) parameters=1290
output (32, 10) total 101770 = 398 KB in float32
```

Now the difference between loops and matrices, checking that the results are the same:

```python
W, b = net[0]
def slow(X):
    return np.array([[sum(x[i] * W[i, j] for i in range(len(x))) + b[j] for j in range(W.shape[1])] for x in X])

start = time.perf_counter(); a = slow(X); loops = time.perf_counter() - start
start = time.perf_counter()
for _ in range(100):
    c = X @ W + b
matrix = (time.perf_counter() - start) / 100
print("same result:", np.allclose(a, c), " matrix is more than 100 times faster:", loops / matrix > 100)

try:
    X.T @ W
except ValueError as error:
    print("ValueError:", str(error)[:60])
```

```text
same result: True  matrix is more than 100 times faster: True
ValueError: matmul: Input operand 1 has a mismatch in its core dimension
```

## Common mistakes

- **Putting an activation after the output layer** when the task does not need it.
- **Mixing up rows and columns.** Some libraries store weights as $(m, n)$, including PyTorch in `nn.Linear`. The computation is the same and the layout differs.
- **Passing one example shaped `(784,)`** to code that expects a batch. Make it `(1, 784)`.
- **Fixing shape errors by trying `.T` at random.** Write the shapes on paper first.

## Exercises

**1.** A network has sizes 100 → 50 → 20 → 3. How many parameters does it have?

<details>
<summary>Solution</summary>

$5050 + 1020 + 63 = 6133$.

</details>

**2.** The input is (64, 300) and the weights (300, 16). What are the shapes of the output and the bias?

<details>
<summary>Solution</summary>

(64, 16) and (16,).

</details>

**3.** A model has 7 billion parameters. How much memory do its weights need in `float32`? In `float16`?

<details>
<summary>Solution</summary>

28 gigabytes, then 14. This is why lower precision is used to run large models on ordinary machines.

</details>

## Summary

- A layer is a matrix product plus a bias, followed by an activation.
- Write the shapes before the code.
- Parameters per layer: $n \times m + m$.
- The forward pass is only computation, and learning comes after it.

## References

1. Nielsen, [Neural Networks and Deep Learning, chapter 2](http://neuralnetworksanddeeplearning.com/chap2.html)
2. Zeiler, Fergus (2013), [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901)
3. Goodfellow et al., [Deep Learning, chapter 6](https://www.deeplearningbook.org/contents/mlp.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/03-layers-and-forward-pass.md) · [Previous: Activation functions](../06-neural-networks/02-activations.md) · [Next: Loss functions](../06-neural-networks/04-loss-functions.md)
<!-- /nav -->
