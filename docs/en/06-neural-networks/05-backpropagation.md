<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/05-backpropagation.md) · [Previous: Loss functions](../06-neural-networks/04-loss-functions.md) · [Next: A neural network without libraries](../06-neural-networks/06-network-from-scratch.md)
<!-- /nav -->

# Backpropagation step by step

## What you will learn

- How every weight learns its share of the error.
- Applying the chain rule to a whole network by hand.
- Writing a small differentiation engine built on the same idea as PyTorch.

## The problem

A network has a million weights and one error at the end. Who is responsible? You could nudge each weight a little and recompute to see its effect, but that means a million forward passes for a single training step. Backpropagation gives you all million answers for the cost of one forward pass and one backward pass. Without it, deep learning as we know it would not exist.

## An everyday example

A dish arrives too salty. The customer tells the waiter "too salty". The waiter asks the cook: how much did the broth affect the saltiness? And the sauce? Then the cook asks whoever made the broth: how much did your salt affect it? Each person knows only their own effect on the next step, multiplies it by the blame they received, and passes it back. Nobody needs to understand the whole kitchen.

## The idea in a picture

```mermaid
flowchart TB
    W["w"] --> M["×"]
    X["x"] --> M
    M -->|"z"| P["+"]
    B["b"] --> P
    P --> R["ReLU"]
    R --> L["Loss"]
    L -.->|"blame flows back"| R
    R -.-> P
    P -.-> M
```

## Explanation

**The chain rule** from the derivatives lesson: if $w$ affects $z$, and $z$ affects $L$, then:

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial w}$$

A network is a long chain of simple operations. Each has an easy **local derivative**:

| Operation | What it passes back |
|---|---|
| $a + b$ | the same gradient to both |
| $a \times b$ | the gradient × the other side |
| ReLU | the gradient if the input was positive, otherwise zero |
| a value used twice | the two gradients add up |

The last row is often forgotten: if a value affects the loss along two paths, its effect is the sum of both.

**Why from back to front?** Because the loss is one number and the weights are many. Starting from the loss, we compute the gradient of each intermediate value once and reuse it for everything before it. Starting from the weights, we would repeat the work for each one.

**For whole layers** we write the rule with matrices. If $Z = XW + b$ and we receive $G = \partial L / \partial Z$ from ahead:

$$\frac{\partial L}{\partial W} = X^\top G \qquad \frac{\partial L}{\partial b} = \sum_{\text{rows}} G \qquad \frac{\partial L}{\partial X} = G W^\top$$

Do not memorise these, derive them from the shapes: the gradient of $W$ must have exactly the shape of $W$, and there is only one natural way to multiply $X$ and $G$ that gives it.

**The price is memory.** The backward pass needs the values computed in the forward pass, so we must keep them. This is why training needs far more memory than using a model.

## Work it out by hand

$x = 3$, $w = 2$, $b = -1$, and the correct answer is 4. The neuron uses ReLU and the loss is the squared error.

- **Forward:** $z = 6 - 1 = 5$, $a = 5$, $L = (5-4)^2 = 1$.
- **Backward:** $\partial L/\partial a = 2(5-4) = 2$. ReLU is positive, so 2 passes.
- $\partial L/\partial b = 2$ and $\partial L/\partial w = 2 \times x = 6$.
- **Update** with rate 0.01: $w = 1.94$ and $b = -1.02$. The new output is 4.8 and the loss 0.64. It improved.

## Try it in code

Here is a complete differentiation engine in about thirty lines, with its idea taken from the teaching project micrograd [2]. Every value remembers where it came from:

```python
class Value:
    def __init__(self, data, parents=()):
        self.data, self.grad = data, 0.0
        self.parents = parents                   # pairs: (previous value, local derivative)

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    def relu(self):
        return Value(max(0.0, self.data), ((self, float(self.data > 0)),))

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if v not in seen:
                seen.add(v)
                for parent, _ in v.parents:
                    visit(parent)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):                # each value after everything that used it
            for parent, local in v.parents:
                parent.grad += v.grad * local    # += because a value may be used twice

x, w, b = Value(3.0), Value(2.0), Value(-1.0)
error = (w * x + b).relu() + (-4.0)
loss = error * error
loss.backward()
print("loss", loss.data, "dw", w.grad, "db", b.grad)
```

```text
loss 1.0 dw 6.0 db 2.0
```

The engine matched the hand calculation. Now we let it solve XOR, the problem that beat a single neuron, without giving it the weights:

```python
import random

def train(seed, steps=600, hidden=4):
    rng = random.Random(seed)
    new = lambda: Value(rng.uniform(-1, 1))
    layer1 = [([new(), new()], new()) for _ in range(hidden)]
    layer2 = ([new() for _ in range(hidden)], new())
    weights = [v for ws, b in layer1 + [layer2] for v in (*ws, b)]

    def predict(a, b):
        h = [(ws[0] * a + ws[1] * b + bias).relu() for ws, bias in layer1]
        return sum((w * v for w, v in zip(layer2[0], h)), layer2[1])

    data = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
    for _ in range(steps):
        total = Value(0.0)
        for point, target in data:
            e = predict(*point) + (-target)
            total = total + e * e
        for v in weights:
            v.grad = 0.0
        total.backward()
        for v in weights:
            v.data -= 0.05 * v.grad
    return total.data, [round(predict(*p).data, 2) for p, _ in data]

for seed in range(4):
    loss, outputs = train(seed)
    print(f"seed={seed} loss={loss:.4f} outputs={outputs}")
```

```text
seed=0 loss=0.0000 outputs=[0.0, 1.0, 1.0, 0.0]
seed=1 loss=0.5000 outputs=[0.5, 1.0, 0.5, 0.0]
seed=2 loss=0.0000 outputs=[0.0, 1.0, 1.0, 0.0]
seed=3 loss=0.5000 outputs=[0.5, 1.0, 0.5, 0.0]
```

The network found weights by itself. You may notice that some starts do not reach the solution: ReLU neurons died or training got stuck. That is why initialisation and the number of neurons matter, the topic of a coming lesson.

## Common mistakes

- **Forgetting to zero the gradients before each step.** They pile up on the old ones. You will meet this mistake in PyTorch too.
- **Using `=` instead of `+=`** when a value is used more than once.
- **Updating a weight before the backward pass is complete.** Compute all gradients first.
- **Writing a derivative without checking it.** Always compare it with small differences.

## Exercises

**1.** $L = (a \times b) + a$ with $a = 3$ and $b = 4$. Compute the gradients of $a$ and $b$ by hand.

<details>
<summary>Solution</summary>

The gradient of $a$ comes along two paths: $b + 1 = 5$. The gradient of $b$ is $a = 3$.

</details>

**2.** Add a `tanh` function to the engine. What is its local derivative?

<details>
<summary>Solution</summary>

After `t = math.tanh(self.data)`, return `Value(t, ((self, 1 - t * t),))`.

</details>

**3.** $X$ has shape (32, 784) and $G$ has shape (32, 128). What is the shape of $X^\top G$, and does it match $W$?

<details>
<summary>Solution</summary>

(784, 128), exactly the shape of $W$.

</details>

## Summary

- Each operation multiplies the gradient it receives by its local derivative and passes it back.
- We start from the loss because it is one number and the weights are many.
- Gradients add up when a value is used more than once.
- The method must keep intermediate values, which costs memory.

## References

1. Rumelhart, Hinton, Williams (1986), [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0)
2. Karpathy, [micrograd](https://github.com/karpathy/micrograd)
3. Stanford CS231n, [Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/05-backpropagation.md) · [Previous: Loss functions](../06-neural-networks/04-loss-functions.md) · [Next: A neural network without libraries](../06-neural-networks/06-network-from-scratch.md)
<!-- /nav -->
