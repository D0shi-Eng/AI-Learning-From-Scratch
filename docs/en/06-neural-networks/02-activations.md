<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/02-activations.md) · [Previous: The artificial neuron](../06-neural-networks/01-the-neuron.md) · [Next: Layers and the forward pass](../06-neural-networks/03-layers-and-forward-pass.md)
<!-- /nav -->

# Activation functions

## What you will learn

- Why a network collapses into a straight line without an activation function.
- Comparing sigmoid, tanh, ReLU and GELU.
- Vanishing gradients and dead neurons, in numbers.

## The problem

You stacked ten layers to get a powerful model, and the result matched linear regression exactly. Your code is right, but you left out something small between the layers. That small thing is the whole difference between a "deep network" and a long, expensive multiplication table.

## An everyday example

You have flat mirrors. However many you place one after another, the image keeps its straight edges, and you could replace them all with one or two. Put a single curved mirror between them and the images start to bend. Linear layers are the flat mirrors, and the activation function is the curve.

## The idea in a picture

```mermaid
flowchart TB
    L1["Linear layer"] --> A["Activation: a bend"]
    A --> L2["Linear layer"]
    L2 --> A2["Activation: a bend"]
    A2 --> O["A complex shape"]
```

## Explanation

**Why the collapse?** Two linear layers in a row: $W_2(W_1 x) = (W_2 W_1) x$. The product of two matrices is one matrix. So a thousand linear layers equal a single layer. We put a **non-linear** function between them so that they cannot be merged.

| Function | Formula | Range | Where you find it |
|---|---|---|---|
| Sigmoid | $1/(1+e^{-z})$ | 0 to 1 | probability output, LSTM gates |
| Tanh | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | −1 to 1 | recurrent networks |
| ReLU | $\max(0, z)$ | 0 and up | image networks |
| GELU | $z \cdot \Phi(z)$ | about −0.17 and up | many transformer models |

The symbol $\Phi(z)$ is the probability that a number from the normal distribution is smaller than $z$. So GELU resembles ReLU with a smooth corner.

**Vanishing gradients.** The slope of the sigmoid never exceeds 0.25 and approaches zero at the ends. The gradient travels through all layers multiplied by the slope: after ten layers it is at best $0.25^{10} \approx 0.000001$ when weights are around 1. So the first layers learn almost nothing. This problem held deep networks back for years.

**Why did ReLU succeed?** Its slope is exactly 1 for every positive value, so the gradient passes without shrinking. It is also faster to compute: one comparison. But it has a flaw: its slope is zero for every negative value. If a neuron's sum becomes negative for all examples it stops learning, and is called a **dead ReLU**. The cause is often a large learning rate. Remedies include Leaky ReLU, which gives the negative side a small slope, and the smooth GELU.

**What do you choose?** In hidden layers start with ReLU or GELU. In the output layer choose by task: nothing for continuous numbers, sigmoid for yes or no, and softmax for choosing one of several classes. In modern language models you will also see SwiGLU, which we explain in the language model modules.

## Work it out by hand

$z = 2$ and then $z = -2$:

- Sigmoid: 0.88 and 0.12, with slope $0.88 \times 0.12 \approx 0.105$ in both cases.
- ReLU: 2 and 0, with slopes 1 and 0.

## Try it in code

```python
import math
import numpy as np

rng = np.random.default_rng(0)
W1, W2, x = rng.normal(size=(8, 4)), rng.normal(size=(3, 8)), rng.normal(size=4)
print("two linear layers equal one:", np.allclose(W2 @ (W1 @ x), (W2 @ W1) @ x))

functions = {
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z: np.exp(-z) / (1 + np.exp(-z)) ** 2),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(0, z), lambda z: (z > 0) * 1.0),
}
for name, (f, slope) in functions.items():
    print(f"{name:8} f(-2)={f(-2.0):6.3f} f(2)={f(2.0):.3f} slope(2)={slope(2.0):.3f}")

def gelu(z):
    return z * 0.5 * (1 + math.erf(z / math.sqrt(2)))
print("gelu", [round(gelu(z), 3) for z in (-2, -0.75, 0, 2)])
```

```text
two linear layers equal one: True
sigmoid  f(-2)= 0.119 f(2)=0.881 slope(2)=0.105
tanh     f(-2)=-0.964 f(2)=0.964 slope(2)=0.071
relu     f(-2)= 0.000 f(2)=2.000 slope(2)=1.000
gelu [-0.046, -0.17, 0.0, 1.954]
```

Now we pass a gradient of size 1 backwards through 20 layers and measure what reaches the first:

```python
def first_layer_gradient(name, depth=20, width=100):
    f, slope = functions[name]
    scale = {"sigmoid": 1.0, "tanh": 1.0, "relu": 2.0}[name]        # a common starting variance for each
    rng = np.random.default_rng(0)
    layers, a = [], rng.normal(size=width)
    for _ in range(depth):
        W = rng.normal(0, math.sqrt(scale / width), (width, width))
        z = W @ a
        layers.append((W, slope(z)))
        a = f(z)
    g = np.ones(width) / math.sqrt(width)
    for W, s in reversed(layers):
        g = W.T @ (g * s)
    return np.linalg.norm(g)

for name in functions:
    print(f"{name:8} gradient at the first layer: {first_layer_gradient(name):.1e}")

z = rng.normal(size=(1000, 50)) @ rng.normal(size=(50, 200))
for shift in (0, -20):
    print(f"bias {shift:3}: dead neurons {((z + shift) <= 0).all(axis=0).mean():.0%}")
```

```text
sigmoid  gradient at the first layer: 1.7e-13
tanh     gradient at the first layer: 1.8e-01
relu     gradient at the first layer: 6.1e+00
bias   0: dead neurons 0%
bias -20: dead neurons 20%
```

Almost nothing arrived with the sigmoid. The gradient shrank a little with tanh, and with ReLU it kept roughly its usual size. In the last two lines we pushed the bias to a large negative value, as an excessive learning rate might, and one neuron in five died: no example wakes them up.

## Common mistakes

- **Putting ReLU on the output layer** of a model that must predict negative values.
- **Applying softmax or sigmoid twice:** once in the model and again inside the loss function.
- **Forgetting the activation between two layers.** No error appears, but a layer is lost.
- **Using sigmoid in many hidden layers.**

## Exercises

**1.** What is the largest slope of the sigmoid, and at which $z$?

<details>
<summary>Solution</summary>

The slope is $a(1-a)$, largest at $a = 0.5$, that is $z = 0$, where it equals 0.25.

</details>

**2.** Which output activation do you choose for predicting: temperature? Whether an image is a cat? Which digit from 0 to 9?

<details>
<summary>Solution</summary>

None, then sigmoid, then softmax over ten outputs.

</details>

**3.** In a ReLU network, 40% of the neurons output zero for a given example. Is this a problem?

<details>
<summary>Solution</summary>

No, it is normal and useful, since each example activates its own set of neurons. The problem is a neuron that is zero for **all** examples.

</details>

## Summary

- Without a non-linear activation all layers equal one layer.
- The sigmoid's small slope makes gradients vanish in deep networks.
- ReLU preserves the gradient but may die.
- Choose the output activation by the task.

## References

1. Glorot et al. (2011), [Deep Sparse Rectifier Neural Networks](https://proceedings.mlr.press/v15/glorot11a.html)
2. Hendrycks, Gimpel (2016), [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)
3. PyTorch, [Non-linear Activations](https://docs.pytorch.org/docs/stable/nn.html#non-linear-activations-weighted-sum-nonlinearity)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/02-activations.md) · [Previous: The artificial neuron](../06-neural-networks/01-the-neuron.md) · [Next: Layers and the forward pass](../06-neural-networks/03-layers-and-forward-pass.md)
<!-- /nav -->
