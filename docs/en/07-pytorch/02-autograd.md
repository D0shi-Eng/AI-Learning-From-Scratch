<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/02-autograd.md) · [Previous: Tensors](../07-pytorch/01-tensors.md) · [Next: Building models with nn.Module](../07-pytorch/03-modules.md)
<!-- /nav -->

# Autograd

## What you will learn

- Letting PyTorch compute every gradient for you.
- The meaning of `requires_grad`, `backward` and `no_grad`.
- Checking its result against the engine you wrote earlier.

## The problem

You wrote five lines of backward pass for a two-layer network and needed a check to trust them. Imagine a model with a hundred layers of ten kinds. Nobody derives that by hand. We need a tool that watches the forward computation and then applies the chain rule by itself. That tool is **autograd**.

## An everyday example

You walk through a maze unrolling a thread behind you. You need no map to return: follow the thread back. Autograd lays this thread during the forward pass, recording each operation and its inputs. When you call `backward()`, it follows the thread from the loss to every weight. After the return the thread is thrown away, and a new one is laid at the next step.

## The idea in a picture

```mermaid
flowchart TB
    W["w<br/>requires_grad"] --> M["MulBackward"]
    X["x"] --> M
    M --> A["AddBackward"]
    B["b<br/>requires_grad"] --> A
    A --> P["PowBackward"]
    P --> L["loss"]
    L -.->|"backward()"| W
    L -.-> B
```

## Explanation

**The idea is the same** one you wrote in the `Value` class: every result remembers its parents and its local derivative. The difference is that PyTorch works on whole tensors and knows the derivatives of hundreds of operations.

**Four rules are enough:**

1. Set `requires_grad=True` on whatever needs a gradient. The weights of ready-made layers already have it.
2. Call `loss.backward()` on a **single number**. The gradients appear in `.grad` with the same shape as the weight.
3. Gradients **accumulate**. Each call adds to `.grad` instead of replacing it, so zero it before every step.
4. Put updates and evaluation inside `torch.no_grad()`, so that nothing is recorded needlessly, which saves memory and time.

**Why accumulate instead of replacing?** Because a value used twice needs the sum of its gradients, as you saw. Accumulation has a second benefit: if a batch of 64 does not fit in memory, pass four batches of 16 and then update once. This is called **gradient accumulation**.

**When is the thread thrown away?** After `backward()`, PyTorch deletes the intermediate values to save memory. So a second call on the same loss gives an error, and you must compute it again.

**Cutting on purpose.** `x.detach()` gives the same value cut off from the thread, so no gradient passes through it. It is useful for storing a value to display, and when one of two models is a teacher we do not want to train.

## Work it out by hand

$L = (wx + b - y)^2$ with $w=2$, $x=3$, $b=-1$, $y=4$. The error is $5 - 4 = 1$, so $\partial L/\partial w = 2 \times 1 \times 3 = 6$ and $\partial L/\partial b = 2$. These are the same numbers as in the backpropagation lesson.

## Try it in code

```python
import torch

w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-1.0, requires_grad=True)

def loss():
    return (w * 3 + b - 4) ** 2

value = loss()
value.backward()
print("loss", value.item(), "dw", w.grad.item(), "db", b.grad.item(), "| recorded:", value.grad_fn.name())

loss().backward()
print("second call without zeroing: dw", w.grad.item())
w.grad = None
loss().backward()
print("after zeroing: dw", w.grad.item())

with torch.no_grad():
    print("recorded inside no_grad?", loss().requires_grad)
print("detached passes no gradient:", (w * 3).detach().requires_grad)
```

```text
loss 1.0 dw 6.0 db 2.0 | recorded: PowBackward0
second call without zeroing: dw 12.0
after zeroing: dw 6.0
recorded inside no_grad? False
detached passes no gradient: False
```

Now we rewrite the NumPy network: only the forward pass, leaving the rest to autograd. We compare it with the formulas we derived by hand:

```python
torch.manual_seed(0)
X, y = torch.randn(32, 64, dtype=torch.float64), torch.randint(0, 10, (32,))
W1 = (torch.randn(64, 16, dtype=torch.float64) * 0.17).requires_grad_()
W2 = (torch.randn(16, 10, dtype=torch.float64) * 0.25).requires_grad_()

H = (X @ W1).relu()
torch.nn.functional.cross_entropy(H @ W2, y).backward()

with torch.no_grad():
    G2 = (H @ W2).softmax(dim=1)
    G2[torch.arange(32), y] -= 1
    G2 /= 32
    G1 = (G2 @ W2.T) * (H > 0)
    print("W2 matches:", torch.allclose(W2.grad, H.T @ G2), " W1 matches:", torch.allclose(W1.grad, X.T @ G1))
```

```text
W2 matches: True  W1 matches: True
```

A perfect match. Finally, gradient accumulation: four small batches equal one large batch if we divide the loss by their number.

```python
full = W1.grad.clone()
W1.grad = None
for part_x, part_y in zip(X.chunk(4), y.chunk(4)):
    small = torch.nn.functional.cross_entropy((part_x @ W1).relu() @ W2, part_y)
    (small / 4).backward()
print("4 small batches equal 1 large:", torch.allclose(W1.grad, full))
```

```text
4 small batches equal 1 large: True
```

## Common mistakes

- **Forgetting to zero the gradients.** The most famous PyTorch mistake, and it gives no message.
- **Summing the loss for display with `total += loss`.** The whole thread stays in memory until it fills. Use `loss.item()`.
- **Evaluating without `no_grad`.** It works but wastes memory.
- **Modifying a tensor in place when the backward pass needs it.** A `RuntimeError` mentions an `inplace operation`.

## Exercises

**1.** You call `backward()` three times on the same loss (recomputed each time) without zeroing, and the correct gradient is 6. What is `.grad`?

<details>
<summary>Solution</summary>

18. It is as if you had tripled the learning rate.

</details>

**2.** Why is there an error if you call `backward()` on a tensor of shape (32,)?

<details>
<summary>Solution</summary>

Because the gradient is defined for a single number. Take `.mean()` or `.sum()` first.

</details>

**3.** Use autograd to find the derivative of $x^3 - 2x$ at $x = 2$.

<details>
<summary>Solution</summary>

`x = torch.tensor(2.0, requires_grad=True); (x**3 - 2*x).backward(); x.grad` gives 10, which is $3 \times 4 - 2$.

</details>

## Summary

- Autograd records operations and then applies the chain rule.
- Gradients accumulate, so zero them at every step.
- Use `no_grad` for evaluation and `detach` to cut.
- Gradient accumulation imitates a batch larger than your memory.

## References

1. PyTorch, [Automatic Differentiation with torch.autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
2. PyTorch, [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
3. Paszke et al. (2019), [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/02-autograd.md) · [Previous: Tensors](../07-pytorch/01-tensors.md) · [Next: Building models with nn.Module](../07-pytorch/03-modules.md)
<!-- /nav -->
