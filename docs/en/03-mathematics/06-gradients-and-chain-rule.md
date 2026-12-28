<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/06-gradients-and-chain-rule.md) · [Previous: Derivatives: measuring the effect of change](../03-mathematics/05-derivatives.md) · [Next: Gradient descent](../03-mathematics/07-gradient-descent.md)
<!-- /nav -->

# Gradients and the chain rule

## What you will learn

- Moving from the derivative of one weight to the gradient of all weights.
- The chain rule, the idea behind backpropagation.
- Computing the gradient of a whole neuron by hand and then checking it in code.

## The problem

We know how to move one weight. But a model has many, and some sit at the start of the network, far from the loss. Such a weight changes its layer's output, which changes the next layer, and the next, until the loss. How do we find a distant weight's share of the final error?

## An everyday example

Three connected gears. When the first turns once, the second turns twice. When the second turns once, the third turns three times. How many times does the third turn if the first turns once? $2 \times 3 = 6$. You did not need to measure the link between the first and third directly. You multiplied the local effects along the way. That is the entire chain rule.

## The idea in a picture

```mermaid
flowchart TB
    W["w"] -->|"dz/dw = x"| Z["z = wx + b"]
    B["b"] -->|"dz/db = 1"| Z
    Z -->|"da/dz = a(1-a)"| A["a = sigmoid(z)"]
    A -->|"dL/da = 2(a-y)"| L["Loss L = (a-y)²"]
```

## Explanation

**A partial derivative** is an ordinary derivative with respect to one weight while all the others stay fixed. We write it $\frac{\partial L}{\partial w}$, meaning: how much does the loss change if I move only this weight?

**The gradient** is a vector that gathers all the partial derivatives. If the model has a million weights, the gradient has a million numbers, one for each. We write it $\nabla L$. It has a beautiful geometric meaning: it points in the direction of **steepest ascent**. We want to go down, so we walk the opposite way.

An example: $f(x, y) = x^2 + 3y$. Fixing $y$ gives $\frac{\partial f}{\partial x} = 2x$, and fixing $x$ gives $\frac{\partial f}{\partial y} = 3$. So the gradient at the point $(1, 5)$ is $(2, 3)$.

**The chain rule.** If $w$ affects $z$ and $z$ affects $L$, the total effect is the product of the two:

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial w}$$

If the effect arrives by **two paths**, we add their results. So the whole rule is: multiply along a path and add across paths.

**Backpropagation** is the chain rule organised cleverly. We start at the loss and move backwards, storing the product at each station, so every earlier weight uses it without computing it again. This gives us millions of derivatives for about the cost of running the model a few times, instead of running it millions of times.

**Vanishing and exploding.** Because we multiply many numbers, deep networks face a problem. If each local effect is 0.25, after ten layers the product is $0.25^{10} \approx 0.000001$, and the first layers do not learn. If each is 3, it becomes about 59 thousand, and training blows up. Many modern designs, such as ReLU and residual connections, exist to treat this problem.

## Work it out by hand

A neuron has $w = 0.5$ and $b = 0$, the input is $x = 2$, and the correct answer is $y = 1$:

1. Forward: $z = 0.5 \times 2 + 0 = 1$, then $a = \text{sigmoid}(1) \approx 0.731$, then $L = (0.731 - 1)^2 \approx 0.072$.
2. Backward: $\frac{\partial L}{\partial a} = 2(0.731 - 1) \approx -0.538$.
3. Then $\frac{\partial a}{\partial z} = 0.731 \times 0.269 \approx 0.197$.
4. The product at $z$: $-0.538 \times 0.197 \approx -0.106$.
5. Finally $\frac{\partial L}{\partial w} = -0.106 \times 2 \approx -0.211$, and $\frac{\partial L}{\partial b} \approx -0.106$.

The gradient is negative, so raising the weight lowers the loss. That makes sense, since we want the output to move closer to 1.

## Try it in code

```python
import math

def forward(w, b, x, y):
    z = w * x + b
    a = 1 / (1 + math.exp(-z))
    return z, a, (a - y) ** 2

def backward(w, b, x, y):
    z, a, loss = forward(w, b, x, y)
    dL_da = 2 * (a - y)
    dL_dz = dL_da * a * (1 - a)      # stored because both w and b need it
    return dL_dz * x, dL_dz * 1

w, b, x, y = 0.5, 0.0, 2.0, 1.0
grad_w, grad_b = backward(w, b, x, y)

h = 1e-6
check_w = (forward(w + h, b, x, y)[2] - forward(w - h, b, x, y)[2]) / (2 * h)
check_b = (forward(w, b + h, x, y)[2] - forward(w, b - h, x, y)[2]) / (2 * h)
print(f"chain rule: {grad_w:.6f} {grad_b:.6f}")
print(f"numeric   : {check_w:.6f} {check_b:.6f}")

print("after 10 layers:", f"{0.25 ** 10:.7f}", 3 ** 10)
```

```text
chain rule: -0.211508 -0.105754
numeric   : -0.211508 -0.105754
after 10 layers: 0.0000010 59049
```

The chain rule matches the numerical measurement to six digits. This is called a **gradient check**, and it is your best friend when you write backpropagation yourself. You will write it for a full network in the neural networks module.

## Common mistakes

- **Forgetting one link in the chain**, such as the activation's derivative. The error falls slowly and no message appears.
- **Adding the effects along one path** instead of multiplying them.
- **Thinking the gradient is the update itself.** The update is minus the gradient times the learning rate.
- **Checking the gradient at a sharp point**, such as zero in ReLU. The numerical derivative misleads you there.

## Exercises

**1.** Compute the gradient of $f(x, y) = x^2 y$ at the point $(3, 2)$.

<details>
<summary>Solution</summary>

$\frac{\partial f}{\partial x} = 2xy = 12$ and $\frac{\partial f}{\partial y} = x^2 = 9$. The gradient is $(12, 9)$.

</details>

**2.** If $z = 3w$ and $L = z^2$, compute $\frac{dL}{dw}$ at $w = 2$ with the chain rule and then by direct substitution.

<details>
<summary>Solution</summary>

The chain: $2z \times 3 = 2 \times 6 \times 3 = 36$. Directly: $L = 9w^2$, whose derivative is $18w = 36$.

</details>

**3.** The largest value of sigmoid's derivative is 0.25. Why does this make it a poor choice between the layers of a deep network?

<details>
<summary>Solution</summary>

Because the gradient is multiplied by at most 0.25 at each layer, so it vanishes before reaching the first layers. The derivative of ReLU is 1 for positive values and does not shrink it.

</details>

## Summary

- The gradient is a vector with one derivative per weight, and it points to the steepest ascent.
- The chain rule: multiply along a path and add across paths.
- Backpropagation is the chain rule run backwards from the loss while storing results.
- Check your gradients numerically.

## References

1. Rumelhart, Hinton, Williams (1986), [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0)
2. 3Blue1Brown, [Neural networks](https://www.3blue1brown.com/topics/neural-networks)
3. Parr, Howard (2018), [The Matrix Calculus You Need For Deep Learning](https://arxiv.org/abs/1802.01528)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/06-gradients-and-chain-rule.md) · [Previous: Derivatives: measuring the effect of change](../03-mathematics/05-derivatives.md) · [Next: Gradient descent](../03-mathematics/07-gradient-descent.md)
<!-- /nav -->
